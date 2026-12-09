"""Learn per-child remaining distance from local cubie-pattern-distance trees."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn

class DistanceNet(nn.Module):
    def __init__(self,kind,width=32):
        super().__init__()
        self.kind=kind
        self.register_buffer('eye',torch.eye(6))
        self.register_buffer('shift',torch.tensor([1,4,5,3,2,1]))
        if kind=='shared':
            self.network=nn.Sequential(nn.Linear(28,2*width),nn.LayerNorm(2*width),nn.SiLU(),
                                       nn.Linear(2*width,2*width),nn.SiLU(),nn.Linear(2*width,1))
        else:
            self.encode=nn.Sequential(nn.Linear(10,width),nn.SiLU(),nn.Linear(width,width))
            self.start=nn.Linear(10,width)
            self.read=nn.Sequential(nn.Linear(3*width+1,width),nn.LayerNorm(width),
                                    nn.SiLU(),nn.Linear(width,width),nn.SiLU(),nn.Linear(width,1))
    def forward(self,x):
        valid=x[...,0]!=255
        root=valid[:,:,0]
        raw=x.float()
        v=torch.where(valid[...,None],(raw-5)/3,0)
        node=torch.cat([v,valid[...,None].float()],-1)
        h=torch.maximum(raw[:,:,0].amax(-1),1+raw[:,:,1:].amax(-1).amin(-1))
        # At goal the child's exact distance is zero; no outward continuation is needed.
        # Reversing the first turn is disallowed in supplied grandchildren. The excluded
        # reversal can achieve a shorter path, so this anchor can exceed a child's distance.
        h=torch.where(raw[:,:,0].amax(-1)==0,0,h)
        h=torch.where(root,h,0)
        if self.kind=='shared':
            ctx=torch.cat([node.flatten(2),self.eye.expand(len(x),-1,-1),h[:,:,None]/10],-1)
            res=self.network(ctx).squeeze(-1)
        else:
            start=torch.cat([node[:,:,0],self.eye.expand(len(x),-1,-1),h[:,:,None]/10],-1)
            delta=(raw[:,:,1:].amax(-1)-raw[:,:,0].amax(-1)[:,:,None])
            extra=torch.where(valid[:,:,1:],delta,0).clamp(-2,2)[:,:,:,None]
            child=self.encode(torch.cat([node[:,:,1:],self.eye.expand(len(x),6,-1,-1),extra],-1))
            mask=valid[:,:,1:]
            if self.kind=='rewired':
                d=self.eye.long().argmax(1)
                parent=(d[:,None]+self.shift[None,:])%6
                child=child[:,parent,d.expand(6,-1)]
                mask=mask[:,parent,d.expand(6,-1)]
            pooled=(child*mask[...,None]).sum(2)/mask.sum(2,keepdim=True).clamp_min(1)
            peak=child.masked_fill(~mask[...,None],-1000).amax(2)
            peak=torch.where(mask.any(2,keepdim=True),peak,0)
            res=self.read(torch.cat([self.start(start),pooled,peak,h[:,:,None]/10],-1)).squeeze(-1)
        return (h + res).masked_fill(~root,100)
def metrics(v,q):
    mask=q!=255
    val=v[mask]; target=q[mask].astype(float)
    best=q.min(1)
    return dict(mae=float(np.abs(val-target).mean()),rmse=float(np.mean((val-target)**2)**0.5),
                accuracy=float((q[np.arange(len(q)),v.argmin(1)]==best).mean()))
def train(a):
    out=a.out;out.mkdir(exist_ok=True)
    tr,va=[np.load(a.data/(k+'.npz')) for k in ['train','validation']]
    torch.set_num_threads(2)
    for kind in a.models:
        torch.manual_seed(a.seed)
        net=DistanceNet(kind,a.width).to(a.device)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
        x=torch.tensor(tr['x'],device=a.device)
        q=torch.tensor(tr['q'],device=a.device).float()
        val=torch.tensor(va['x'],device=a.device)
        rng=np.random.default_rng(a.seed); best=np.inf; log=[]; start=time.monotonic()
        for epoch in range(a.epochs):
            for ix in np.array_split(rng.permutation(len(x)),(len(x)+1023)//1024):
                z=net(x[ix]);y=q[ix];mask=y!=255
                y_min=y.amin(1,keepdim=True); goal=(y==y_min).float()
                # Weight nearer-optimal moves higher while maintaining absolute distance calibration.
                w=(mask.float()/(1+.25*(y-y_min).clamp_min(0)))
                error=(z-y).clamp(-100,100); reg=(nn.functional.smooth_l1_loss(error,torch.zeros_like(error),reduction='none')*w).sum()/w.sum()
                pref=-(goal*(-2*z).log_softmax(1)).sum(1).div(goal.sum(1)).mean()
                loss=reg+.3*pref
                opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            if epoch+1 in (int(a.epochs*.65),int(a.epochs*.85)):
                for pg in opt.param_groups:pg['lr']*=.4
            with torch.inference_mode():
                zz=torch.cat([net(batch).cpu() for batch in val.split(1024)]).numpy()
            m=metrics(zz,va['q']);log.append(m)
            if m['mae']<best:
                best=m['mae']; torch.save(dict(params={k:v.detach().cpu() for k,v in net.state_dict().items()},kind=kind,width=a.width,epoch=epoch+1),out/(kind+'.pt'))
            print(kind,epoch+1,m,round(time.monotonic()-start,1),flush=True)
        (out/(kind+'.json')).write_text(json.dumps(dict(epochs=log,device=a.device,samples=len(x),parameters=sum(p.numel() for p in net.parameters()),seed=a.seed),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--models',nargs='+',default=['shared','graph','rewired']);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cpu');p.add_argument('--epochs',type=int,default=12);p.add_argument('--seed',type=int,default=119);p.add_argument('--width',type=int,default=32)
    train(p.parse_args())
