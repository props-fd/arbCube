"""Learn a distribution over the 18 physical turns in the scramble's original reference frame."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0,str(ROOT/"model"))
from cubie_policy import CubiePolicy


def encode(model, boards):
    chunks = [model.encode(torch.from_numpy(boards[i:i+2048]))[0].to(torch.uint8)
              for i in range(0,len(boards),2048)]
    return torch.cat(chunks)


def make_prior(history, moves):
    count = np.ones(18) + np.bincount(moves,minlength=18)
    unigram = count/count.sum()
    n1 = np.zeros((28,18))
    np.add.at(n1,(history[:,-1],moves),1)
    prob1 = (n1+12*unigram)/(n1.sum(1,keepdims=True)+12)
    n2 = np.zeros((28,28,18))
    np.add.at(n2,(history[:,0],history[:,1],moves),1)
    return ((n2+30*prob1[None,:,:])/(n2.sum(2,keepdims=True)+30)).astype(np.float32)


def logits(model, colors, hist):
    centers = torch.arange(6,device=colors.device).expand(len(colors),6)
    return model.encoded(colors,centers,hist)[0][:,:18]


def fit(data, output, epochs, device):
    if device=="mps" and not torch.backends.mps.is_available():
        raise RuntimeError("The MPS backend is required for this training run.")
    output.mkdir(exist_ok=True,parents=True)
    boards,h,y,split=(data[k] for k in ("states","hist","moves","split"))
    train=np.flatnonzero(split==0)
    valid=np.random.default_rng(291).choice(np.flatnonzero(split==1),min(16384,(split==1).sum()),replace=False)
    y_t=torch.from_numpy(y.astype(np.int64)).to(device)
    h_t=torch.from_numpy(h.astype(np.int64)).to(device)
    prior=make_prior(h[train],y[train])
    np.save(output/"canonical_prior.npy",prior)
    history={}
    for name,correct in (("graph",True),("rewired",False)):
        torch.manual_seed(829)
        rng=np.random.default_rng(822)
        model=CubiePolicy(use_edges=correct)
        with torch.no_grad():
            model.prior[:,:,:18].copy_(torch.from_numpy(np.log(prior)))
        colors=encode(model,boards).to(device)
        model.to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.0016,weight_decay=.015)
        curves=[]
        best=float("inf")
        start=time.monotonic()
        count=0
        for epoch in range(1,epochs+1):
            model.train()
            for group in np.array_split(rng.permutation(train),int(np.ceil(len(train)/768))):
                ix=torch.as_tensor(group,device=device)
                opt.zero_grad(set_to_none=True)
                out=logits(model,colors[ix],h_t[ix])
                loss=F.cross_entropy(out,y_t[ix])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),3)
                opt.step()
                count+=1
                if count==1:
                    proof={"parameter":str(model.edge_message.weight.device),"loss":str(loss.device),
                           "message_gradient":str(model.edge_message.weight.grad.device),
                           "adam_moment":str(opt.state[model.edge_message.weight]["exp_avg"].device)}
            if epoch in (round(.65*epochs),round(.85*epochs)):
                for group in opt.param_groups:
                    group["lr"]*=.45
            model.eval()
            with torch.inference_mode():
                groups=np.array_split(valid,int(np.ceil(len(valid)/768)))
                p=torch.cat([logits(model,colors[ix],h_t[ix]).cpu() for ix in
                             (torch.as_tensor(g,device=device) for g in groups)])
                labels=torch.from_numpy(y[valid].astype(np.int64))
                nll=F.cross_entropy(p,labels).item()
                curves.append([epoch,nll,float((p.argmax(1)==labels).float().mean())])
            if nll<best:
                best=nll
                torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},output/(name+".pt"))
            print(name,curves[-1],flush=True)
        if device=="mps":
            torch.mps.synchronize()
        history[name]={"epochs":curves,"steps":count,"presentations":len(train)*epochs,
                       "device_check":proof,"seconds":time.monotonic()-start,"seed":829}
    (output/"training.json").write_text(json.dumps({"rows":len(train),"validation":len(valid),
                                                   "torch":str(torch.__version__),"arms":history},indent=2)+"\n")


class FixedGraph:
    def __init__(self,output,arm):
        self.net=CubiePolicy(use_edges=arm=="graph")
        self.net.load_state_dict(torch.load(Path(output)/(arm+".pt"),map_location="cpu",weights_only=True))
        self.net.eval()

    @torch.inference_mode()
    def predict(self,states,history):
        if np.any(states[:,4::9]!=np.arange(6)):
            raise ValueError("FixedGraph expects boards in the scramble's original frame.")
        b=torch.as_tensor(states)
        h=torch.as_tensor(history[:,-2:].copy(),dtype=torch.int64)
        return torch.cat([self.net(b[i:i+768],h[i:i+768])[0][:,:18].log_softmax(1)
                          for i in range(0,len(b),768)]).numpy()


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--data",type=Path,required=True)
    a.add_argument("--output",type=Path,default=HERE/"results")
    a.add_argument("--epochs",type=int,default=9)
    a.add_argument("--device",choices=("mps","cpu"),default="mps")
    args=a.parse_args()
    torch.set_num_threads(1)
    with np.load(args.data) as data:
        fit(data,args.output,args.epochs,args.device)

