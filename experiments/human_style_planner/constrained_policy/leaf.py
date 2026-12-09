"""Estimate intermediate position distances and propagate them through the legal move tree."""
import argparse
from pathlib import Path
import json
import joblib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits
from data import HERE
from network import linear


class LeafModel(nn.Module):
    def __init__(self,width=48):
        super().__init__()
        self.net=nn.Sequential(nn.Linear(18,width),nn.LayerNorm(width),nn.SiLU(),
                               nn.Linear(width,width),nn.SiLU(),nn.Linear(width,5))
    def forward(self,x):
        x=x.float()
        maxd=x.amax(-1,keepdim=True)
        return self.net(torch.cat([(x-maxd)/2,(maxd-5)/2,
                                (x==maxd).float().mean(-1,keepdim=True),
                                (x==maxd-1).float().mean(-1,keepdim=True)],-1))


def make(args):
    from data import IDS, TRANS, trees, teacher, features, build
    engine=build()
    exact=teacher(args.bank)
    rng=np.random.default_rng(91332)
    out={}
    for k in ("train","validation"):
        base=np.load(args.cache/f"{k}.npz")
        state=base["s"]
        first=rng.random((len(state),18)).argsort(1)[:,:2]
        child=TRANS[IDS,first[:,:,None],state[:,None,:]].reshape(-1,6)
        dep=np.take_along_axis(base["q"],first,axis=1).ravel().copy()
        truth=np.empty((len(dep),18),np.uint8)
        exact.child_targets(np.ascontiguousarray(child,np.int32),dep,len(dep),truth)
        grand=TRANS[IDS,np.arange(18)[None,:,None],child[:,None,:]]
        summaries=features(engine,child)[:,:18]
        # Omit a second turn of the same face. Hold out repeated six-piece states across leaf train and validation.
        keep=(first.ravel()[:,None]//3 != np.arange(18)[None,:]//3)
        out[k]=(grand[keep],summaries[keep],truth[keep])
    def state_keys(s):
        return np.ascontiguousarray(s,dtype=np.uint8).view("V6").ravel()
    held = [np.load(args.cache/f"{k}.npz")["s"] for k in ("extra","official","validation")]
    from data import ROOT
    held.append(np.load(ROOT/"pattern_witness/results/uniform_rows.npz")["states"])
    forbidden = np.unique(state_keys(np.concatenate(held)))
    allowed = ~np.isin(state_keys(out["train"][0]),forbidden)
    out["train"] = tuple(v[allowed] for v in out["train"])
    prior=np.unique(state_keys(out["train"][0]))
    np.save(args.cache/"leaf-fitted-states.npy",prior)
    valmask=~np.isin(out["validation"][0].astype(np.uint8).view("V6").ravel(),prior)
    tx,x,y=out["train"];_,vx,vy=out["validation"]
    np.savez_compressed(args.cache/"leaf.npz", x=x,y=y,vx=vx[valmask],vy=vy[valmask])
    print("leaf examples",len(x),len(vx[valmask]),flush=True)


def fit_leaf(args):
    z=np.load(args.cache/"leaf.npz")
    device=args.device
    x=torch.tensor(z["x"],device=device)
    maxd=z["x"].max(1)
    target=z["y"].astype(int)-maxd
    assert target.min()>=0
    y=torch.tensor(target.clip(0,4),device=device)
    vx=torch.tensor(z["vx"],device=device)
    vy=torch.tensor((z["vy"].astype(int)-z["vx"].max(-1)).clip(0,4),device=device)
    rng=np.random.default_rng(7341)
    torch.manual_seed(7341)
    model=LeafModel().to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.002)
    curve=[]
    for epoch in range(12):
        model.train()
        for ix in np.array_split(rng.choice(len(x),120000,replace=False),120):
            logits=model(x[ix]);loss=F.cross_entropy(logits,y[ix])
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
        if epoch in (6,9):
            for g in opt.param_groups:g['lr']*=.5
        with torch.no_grad():
            model.eval()
            logit=torch.cat([model(t) for t in vx.split(1024)])
            dev=float(F.cross_entropy(logit,vy))
        if not curve or dev<min(curve):
            torch.save({k:t.cpu() for k,t in model.state_dict().items()},args.out/"leaf.pt")
        curve.append(dev)
        print(epoch+1,dev,flush=True)
    (args.out/"leaf_fit.json").write_text(json.dumps(dict(examples=len(x),validation_examples=len(vy),
        nll=curve,updates=1440,device=str(next(model.parameters()).grad.device),
        truncated_residuals=int((target>4).sum())),indent=2)+"\n")


@torch.inference_mode()
def leaf_inputs(x,model):
    x=x.float()
    lb=x.amax(-1)
    # Residual class probabilities, positioned in a common absolute distance frame for each branch.
    p=model(x).softmax(-1)
    lo=lb[:,:,1:].amin(-1)
    idx=torch.arange(5,device=x.device)[None,None,None,:]+lo[:,:,None,None]-lb[:,:,:,None]
    probs=torch.gather(p,-1,idx.long().clamp(0,4))
    probs=probs.masked_fill((idx<0)|(idx>4),0)
    value=lb+(p*torch.arange(5,device=x.device)).sum(-1)
    return torch.cat([probs,(value-lo[:,:,None])[...,None],(lb-lo[:,:,None])[...,None],
                      ((lb-5)/2)[...,None]],-1)


class Backup(nn.Module):
    def __init__(self,kind,width):
        super().__init__()
        self.kind=kind
        self.width=width
        if kind=="leaf_flat":
            self.head=nn.Sequential(nn.Linear(18*16*8,192),nn.LayerNorm(192),nn.SiLU(),
                                    nn.Linear(192,96),nn.SiLU(),nn.Linear(96,18))
        elif kind in ("leaf_shared","leaf_sorted"):
            self.head=nn.Sequential(nn.Linear(16*8,width*3),nn.LayerNorm(3*width),nn.SiLU(),
                                    nn.Linear(3*width,2*width),nn.SiLU(),nn.Linear(2*width,1))
        else:
            self.enc=linear(8,width,width)
            self.msg=linear(2*width,width,width)
            self.head=linear(4*width+9,2*width,1)
            self.register_buffer("rep",torch.tensor(np.random.default_rng(513).permutation(270)))
    def forward(self,a):
        x=a.float()
        root=x[:,:,0]
        kid=x[:,:,1:]
        # Classical Bellman backup of individually calibrated successor distances is shared by all models.
        base=kid[:,:,:,5].amin(2)+1+root[:,:,7]*2+5-root[:,:,6]
        base=torch.where(root[:,:,7]==-2.5,0,base)
        if self.kind=="leaf_flat":
            return base+self.head(x.flatten(1))
        if self.kind in ("leaf_shared","leaf_sorted"):
            if self.kind=="leaf_sorted":
                ids=kid[:,:,:,5].argsort(dim=2,stable=True)
                x=torch.cat([root[:,:,None],torch.gather(kid,2,ids[...,None].expand_as(kid))],2)
            return base+self.head(x.flatten(2)).squeeze(-1)
        if self.kind=="leaf_rewired":
            kid=kid.flatten(1,2)[:,self.rep].reshape_as(kid)
        k=self.enc(kid); r=self.enc(root)
        # Parent-to-child context and child-to-parent learned evidence over each legal branch.
        msg=self.msg(torch.cat([k,r[:,:,None].expand_as(k)],-1))
        weighted=(msg*(-3*kid[:,:,:,5:6]).softmax(2)).sum(2)
        evidence=torch.cat([kid[:,:,:,:5].amax(2),kid[:,:,:,:3].sum(2).log1p(),
                            kid[:,:,:,5].amin(2,keepdim=True)],-1)
        return base+self.head(torch.cat([r,msg.mean(2),msg.amax(2),weighted,evidence],-1)).squeeze(-1)


def input_cache(args):
    model=LeafModel().eval()
    model.load_state_dict(torch.load(args.out/"leaf.pt",map_location="cpu",weights_only=True))
    for name in args.split:
        arr=np.load(args.cache/f"{name}-x.npy",mmap_mode="r")
        dest=np.lib.format.open_memmap(args.cache/f"{name}-leaf.npy",mode="w+",dtype="float16",shape=(*arr.shape[:3],8))
        for i in range(0,len(arr),96):
            dest[i:i+96]=leaf_inputs(torch.from_numpy(arr[i:i+96].copy()),model).numpy()
        print("cached",name,len(arr),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode",choices=("make","fit","cache"),required=True)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--bank",type=Path)
    p.add_argument("--out",type=Path,default=HERE/"results")
    p.add_argument("--device",default="cpu")
    p.add_argument("--split",nargs="+",default=["train","validation"])
    a=p.parse_args()
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        {"make":make,"fit":fit_leaf,"cache":input_cache}[a.mode](a)
