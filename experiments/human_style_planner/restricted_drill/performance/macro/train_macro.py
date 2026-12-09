"""Train matched four-macro lookahead models on known two-face drills."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
SIZES = (6,18,54,162)
OFFSETS = (0,6,24,78)
SEED=7321


def metadata():
    costs=np.ones((4,sum(SIZES)),np.float32)
    for depth,(n,start) in enumerate(zip(SIZES,OFFSETS)):
        idx=np.arange(n)
        face=(idx//(n//2)) ^ (depth%2)
        for grammar in range(4):
            costs[grammar,start:start+n]=1+(((idx%3)==1)&(((grammar>>face)&1)==0))
    return torch.tensor(costs)


def commands(v,g):
    # If the half turn is unavailable, either repeated quarter turn realizes
    # this macro at the same command cost. Each is then a legal first command.
    q=v.reshape(-1,2,3)
    mask=torch.stack([(g&1)==0,(g&2)==0],1)
    half=q[:,:,1]
    a=torch.where(mask,torch.minimum(q[:,:,0],half),q[:,:,0])
    c=torch.where(mask,torch.minimum(q[:,:,2],half),q[:,:,2])
    return torch.stack((a,half.masked_fill(mask,1000),c),2).reshape(-1,6)


def backup(x,cost,weight=0.2,rootweight=0.10):
    x=x.float()
    h=x.amax(-1)+weight*x.amin(-1)
    parts=h.split(SIZES,1)
    costs=cost.split(SIZES,1)
    values=[None]*4
    v=parts[-1]
    values[-1]=v
    for i in (2,1,0):
        future=(v+costs[i+1]).reshape(len(v),SIZES[i],3).amin(-1)
        # Two zero projections imply the target.
        v=torch.where(parts[i]==0,0,torch.maximum(parts[i],future))
        values[i]=v
    return v+costs[0]+rootweight*parts[0],values


class MacroNet(nn.Module):
    def __init__(self,kind,width):
        super().__init__()
        self.kind=kind
        self.width=width
        self.register_buffer("cost",metadata())
        self.register_buffer("action",torch.arange(6))
        if kind=="shared":
            # Group each first macro's complete descendants in their original order.
            self.mlp=nn.Sequential(nn.Linear(40*4+6+6,144),nn.LayerNorm(144),
                                   nn.SiLU(),nn.Linear(144,96),nn.SiLU(),nn.Linear(96,1))
        else:
            self.embed=nn.Embedding(24*24,width)
            self.local=nn.Linear(7,width)
            self.merges=nn.ModuleList([nn.Sequential(nn.Linear(width*3+1,width*2),
                      nn.LayerNorm(width*2),nn.SiLU(),nn.Linear(width*2,width))
                      for _ in range(3)])
            self.head=nn.Sequential(nn.Linear(width+6+6,width*2),nn.SiLU(),nn.Linear(width*2,1))
        self.scale=nn.Parameter(torch.tensor(1.2))

    def forward(self,x,g):
        x=x.long()
        c=self.cost[g]
        base,values=backup(x,c)
        values_cat=torch.cat(values,1)
        v=x.float()
        f=torch.cat([(v-7)/4,(c[...,None]-1),((values_cat-7)/4)[...,None]],-1)
        a=self.action
        context=torch.cat([((base-9)/4)[:,:,None].expand(-1,6,1),
                           ((base-base.min(-1,keepdim=True).values)/3)[:,:,None],
                           ((base-base.mean(-1,keepdim=True))/3)[:,:,None],
                           F.one_hot(g,num_classes=4).float()[:,None,:].expand(-1,6,-1)[:,:,:3],
                           F.one_hot(a,num_classes=6).float()[None].expand(len(x),-1,-1)],-1)
        if self.kind=="shared":
            ff=torch.cat([p.reshape(len(x),6,-1) for p in f.split(SIZES,1)]+[context],-1)
            h=self.mlp(ff).squeeze(-1)
        else:
            z=torch.cat([f,(v.amax(-1,keepdim=True)-7)/4,(v.amin(-1,keepdim=True)-7)/4,
                         (v[:,:,0:1]-v[:,:,1:2])/4],-1)
            emb=self.embed(x[:,:,0]*24+x[:,:,1])+self.local(z)
            parts=emb.split(SIZES,dim=1)
            child=parts[-1]
            for j in (2,1,0):
                parents=parts[j]
                if self.kind=="rewired":
                    # Shuffle each sibling column across parents, preserving every
                    # node and fixed classical lower bound. All parents have degree 3.
                    old=child.reshape(len(x),SIZES[j],3,self.width)
                    child=torch.stack([old[:,:,k].roll(i,1) for k,i in enumerate((1,5,7))],2)
                ch=child.reshape(len(x),SIZES[j],3,self.width)
                inp=torch.cat([parents,ch.mean(2),ch.amax(2),((values[j]-7)/4)[:,:,None]],-1)
                child=parents+self.merges[j](inp)
            h=self.head(torch.cat([child,context],-1)).squeeze(-1)
        # Regress a correction to the backed-up component distances, then rank
        # the six permissible first commands by their best macro realization.
        est=commands(base+h,g)
        return -self.scale.exp().clamp(max=12)*est,est


def open_data(path):
    with np.load(path) as z:
        return [torch.as_tensor(z[k]) for k in ("x","y","d")],z["board"]


def scores(net,data,device):
    x,y,d=data
    scores=[]
    with torch.inference_mode():
        for st in range(0,len(x),768):
            ix=torch.arange(st,min(len(x),st+768))
            q,_=net(x[ix].to(device),(ix%4).to(device))
            scores.append(q.float().cpu())
    return torch.cat(scores)


def metric(q,y):
    target=y.float()/y.sum(-1,keepdim=True)
    hits=y.gather(1,q.argmax(1,keepdim=True)).squeeze(1)
    return dict(accuracy=hits.float().mean().item(),ce=-(q.log_softmax(-1)*target).sum(1).mean().item())


def main(args):
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    device=torch.device(args.device)
    print("TRAINING_DEVICE",device,torch.__version__,torch.cuda.get_device_name(0) if device.type=="cuda" else "",flush=True)
    if device.type=="cuda":
        torch.set_float32_matmul_precision("high")
    torch.set_num_threads(3)
    train,_=open_data(args.data/"train.npz")
    valid,_=open_data(args.data/"validation.npz")
    test,boards=open_data(args.data/"test.npz")
    results={}
    pred={}
    for kind in args.models:
        rng=np.random.default_rng(args.seed)
        torch.manual_seed(args.seed)
        net=MacroNet(kind,args.width).to(device)
        optim=torch.optim.AdamW(net.parameters(),lr=0.0025,weight_decay=0.0005)
        history=[]
        best=float("inf")
        steps=0
        train_ix=np.arange(len(train[0]))[:args.limit]
        start=time.monotonic()
        evidence={}
        for epoch in range(args.epochs):
            net.train()
            order=rng.permutation(train_ix)
            for batch in np.array_split(order,(len(order)+args.batch-1)//args.batch):
                ix=torch.from_numpy(batch)
                x,y,d=[a[ix].to(device) for a in train]
                g=(ix%4).to(device)
                q,est=net(x,g)
                weights=y.float()/y.sum(-1,keepdim=True)
                ce=-(q.log_softmax(1)*weights).sum(1).mean()
                dv=(est*weights).sum(1)
                loss=ce+0.14*F.smooth_l1_loss(dv,d.float())
                optim.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(),3)
                optim.step()
                steps+=1
                if steps==1:
                    p=next(p for p in net.parameters() if p.grad is not None and p.numel()>1)
                    evidence=dict(gradient_device=str(p.grad.device),moment_device=str(optim.state[p]["exp_avg"].device),
                                  gradient_norm=float(p.grad.norm().item()))
            if epoch+1 in {max(1,int(args.epochs*.65)),max(2,int(args.epochs*.86))}:
                for group in optim.param_groups: group["lr"]*=0.35
            net.eval()
            v=metric(scores(net,valid,device),valid[1])
            history.append(v)
            print(kind,epoch+1,v,flush=True)
            if v["ce"]<best:
                best=v["ce"]
                torch.save({k:a.cpu() for k,a in net.state_dict().items()},out/(kind+".pt"))
        net.load_state_dict(torch.load(out/(kind+".pt"),map_location=device,weights_only=True))
        q=scores(net,test,device)
        pred[kind]=q.numpy().astype("f4")
        results[kind]=dict(test=metric(q,test[1]),validation=history,checkpoint_selection="min validation ce",
                           elapsed=time.monotonic()-start,steps=steps,parameters=sum(p.numel() for p in net.parameters()),
                           evidence=evidence)
        (out/"results.json").write_text(json.dumps(results,indent=2))
        np.savez_compressed(out/"predictions.npz",board=boards,y=test[1].numpy(),**pred)
        print("FINISHED",kind,results[kind]["test"],flush=True)
    (out/"settings.json").write_text(json.dumps({k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=HERE/"data")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--models",nargs="+",default=["graph","shared","rewired"])
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--width",type=int,default=24)
    p.add_argument("--batch",type=int,default=384)
    p.add_argument("--limit",type=int,default=None)
    p.add_argument("--seed",type=int,default=SEED)
    p.add_argument("--device",default="cuda")
    main(p.parse_args())
