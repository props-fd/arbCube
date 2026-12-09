"""Rank moves by adjusting a strong four-frame hand score only when the margins warrant it."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
class Residual(nn.Module):
    def __init__(self,kind='graph',width=24):
        super().__init__();self.kind=kind
        if kind=='shared':
            self.group=nn.Sequential(nn.Linear(7*36+6,56),nn.LayerNorm(56),nn.SiLU(),nn.Linear(56,32),nn.SiLU(),nn.Linear(32,1))
        else:
            self.enc=nn.Sequential(nn.Linear(36,width),nn.LayerNorm(width),nn.SiLU(),nn.Linear(width,width))
            self.visit=nn.Sequential(nn.Linear(width*3+6,2*width),nn.LayerNorm(2*width),nn.SiLU(),nn.Linear(2*width,width),nn.SiLU(),nn.Linear(width,1))
        last=self.group[-1] if kind=='shared' else self.visit[-1];nn.init.zeros_(last.weight);nn.init.zeros_(last.bias)
        self.temp=nn.Parameter(torch.tensor(1.3));self.gate=nn.Parameter(torch.tensor(1.3))
    def forward(self,data):
        raw=data.float();mask=data[...,0]!=255
        x=torch.cat([raw[...,:16],raw[...,16:32]*.25,raw[...,32:]],-1)
        mx=x.max(-1).values;mn=(4*raw[...,16:32].sum(-1)*.25+raw[...,32:].sum(-1))/66
        feat=torch.cat([((x-mx[...,None])/2).clamp(-12,2),mx[...,None]/12,mn[...,None]/12],-1).masked_fill(~mask[...,None],0)
        h=(mx+.1*mn).masked_fill(~mask,1000)
        back=torch.maximum(h[:,:,0],1.5+h[:,:,1:].min(-1).values).masked_fill(~mask[:,:,0],1000)
        diff=(back-back.min(-1,keepdim=True).values).clamp(0,15)
        spread=(h[:,:,1:].min(-1).values-h[:,:,0]).clamp(-3,3)
        ctx=torch.stack([back.clamp_max(20)/12,diff/3,spread,h[:,:,0].clamp_max(20)/12,
                         (h[:,:,1:].min(-1).values).clamp_max(20)/12,
                         (h[:,:,1:]==h[:,:,1:].min(-1,keepdim=True).values).float().sum(-1)/6],-1)
        if self.kind=='shared':v=self.group(torch.cat([feat.flatten(2),ctx],-1)).squeeze(-1)
        else:
            x=self.enc(feat);root=x[:,:,0]; child=x[:,:,1:];ok=mask[:,:,1:]; prob=F.softmax(-4*h[:,:,1:],dim=2)
            if self.kind=='rewired':
                a=torch.arange(6,device=x.device);route=(a[:,None]+torch.tensor([1,4,2,3,5,1],device=x.device))%6
                child=child[:,route,a];ok=ok[:,route,a];prob=prob[:,route,a]
            weighted=(prob[...,None]*child).sum(2)/prob.sum(2,keepdim=True).clamp_min(.01)
            largest=child.masked_fill(~ok[...,None],-100).amax(2)
            v=self.visit(torch.cat([root,weighted,largest,ctx],-1)).squeeze(-1)
        logits=-self.temp.exp().clamp(max=15)*back+F.softplus(self.gate)*v
        return logits.masked_fill(~mask[:,:,0],-1000),back
def score(npz,net,device):
    x=torch.from_numpy(npz['x']);y=npz['y'];out=[]
    with torch.inference_mode():
        for p in x.split(512):out.append(net(p.to(device))[0].cpu().numpy())
    score=np.concatenate(out);best=y[np.arange(len(y)),score.argmax(1)].mean()
    nll=np.logaddexp.reduce(score,axis=1,keepdims=True)-score
    return float((nll*y).sum(1).__truediv__(y.sum(1)).mean()),float(best)
def fit(a):
    src=a.data;out=a.out;out.mkdir(exist_ok=True);torch.set_num_threads(2)
    arrays={}
    for side in ('near','far'):
        for split in ('train','validation'):
            with np.load(src/(side+'_'+split+'.npz')) as z:arrays[side,split]={k:z[k] for k in ('x','y')}
    va=[arrays[s,'validation'] for s in ('near','far')]
    for kind in a.models:
        torch.manual_seed(a.seed);net=Residual(kind).to(a.device)
        op=torch.optim.AdamW(net.parameters(),lr=.0018,weight_decay=.001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(op,a.epochs,eta_min=.0002)
        rng=np.random.default_rng(a.seed);hist=[];best=np.inf
        # Keep the difficult split dominant while including near-goal and easy examples.
        sets=[arrays[s,'train'] for s in ('near','far')];t0=time.monotonic()
        for ep in range(a.epochs):
            far=rng.permutation(len(sets[1]['x']))[:30000]
            near=rng.choice(len(sets[0]['x']),len(far)//4,replace=False)
            x0=np.concatenate((sets[0]['x'][near],sets[1]['x'][far]));y0=np.concatenate((sets[0]['y'][near],sets[1]['y'][far]))
            x=torch.tensor(x0,device=a.device);y=torch.tensor(y0,dtype=torch.float32,device=a.device)
            for ix in np.array_split(rng.permutation(len(x)),(len(x)+511)//512):
                log,back=net(x[ix]);label=y[ix]
                sorted_b=back.topk(2,dim=1,largest=False).values
                # Focus residual training on close classical decisions.
                w=.3+.7*torch.exp(-.7*(sorted_b[:,1]-sorted_b[:,0]).clamp_min(0))
                ce=-(log.log_softmax(1)*label).sum(1)/label.sum(1);loss=(ce*w).mean()
                op.zero_grad(set_to_none=True);loss.backward();op.step()
            sched.step();near_res,far_res=[score(v,net,a.device) for v in va]
            crit=.2*near_res[0]+.8*far_res[0]
            hist.append({'epoch':ep+1,'near':near_res,'far':far_res})
            if crit<best:
                best=crit;torch.save({'state':{k:t.detach().cpu() for k,t in net.state_dict().items()},'kind':kind},out/(kind+'.pt'))
            print(kind,ep+1,near_res,far_res,round(time.monotonic()-t0,1),flush=True)
        (out/(kind+'.json')).write_text(json.dumps(dict(validation=hist,params=sum(v.numel() for v in net.parameters()),device=a.device),indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--models',nargs='+',default=['graph','shared','rewired'])
    p.add_argument('--epochs',type=int,default=14);p.add_argument('--seed',type=int,default=29119);p.add_argument('--device',default='cpu')
    fit(p.parse_args())
