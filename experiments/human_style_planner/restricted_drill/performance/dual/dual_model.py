"""Predict shortest moves from the start side and the goal side of a candidate turn."""
import torch
from torch import nn

class DualRank(nn.Module):
    def __init__(self,kind='graph',width=32):
        super().__init__()
        self.kind=kind
        self.width=width
        w=width
        if kind=='shared':
            self.enc=nn.Sequential(nn.Linear(147,w),nn.LayerNorm(w),nn.SiLU(),nn.Linear(w,w),nn.SiLU())
            self.head=nn.Sequential(nn.Linear(w*2+1,w),nn.SiLU(),nn.Linear(w,1))
        else:
            self.enc=nn.Sequential(nn.Linear(6,w),nn.SiLU(),nn.Linear(w,w),nn.SiLU())
            self.msg=nn.Sequential(nn.Linear(w*3,w),nn.LayerNorm(w),nn.SiLU(),nn.Linear(w,w))
            self.head=nn.Sequential(nn.Linear(5*w+1,2*w),nn.LayerNorm(2*w),nn.SiLU(),nn.Linear(2*w,1))
    def forward(self,x):
        valid=x[...,0]!=255
        raw=x.float().masked_fill(~valid[...,None],0)
        hi=raw.max(-1).values
        lo=raw.min(-1).values
        # admissible distances after this turn, backed up independently from both ends
        fwd=hi[:,:,1:7].masked_fill(~valid[:,:,1:7],99).min(-1).values+1
        iv=hi[:,:,7:].reshape(*x.shape[:2],6,7)
        mask=valid[:,:,7:].reshape_as(iv)
        sub=iv[:,:,:,1:].masked_fill(~mask[:,:,:,1:],99).min(-1).values+1
        # Avoid overestimating when the goal is met before the horizon.
        sub=torch.where(iv[:,:,:,0]==0,0,sub)
        back=torch.maximum(sub,iv[:,:,:,0]).masked_fill(~mask[:,:,:,0],99).min(-1).values+1
        bound=torch.maximum(hi[:,:,0],torch.maximum(fwd,back))
        bound=torch.where(hi[:,:,0]==0,0,bound).masked_fill(~valid[:,:,0],0)
        if self.kind=='shared':
            features=torch.cat((raw/12,valid[...,None].float()),dim=-1).flatten(2)
            h=self.enc(features)
            pool=h.masked_fill(~valid[:,:,0,None],-1e3).amax(1,keepdim=True).expand_as(h)
            fused=torch.cat([h,pool,bound.unsqueeze(-1)/12],-1)
        else:
            diff=(hi-lo)
            v=self.enc(torch.stack([raw[...,0]/12,raw[...,1]/12,hi/12,diff/8,(hi-hi[:,:,:1])/3,valid.float()],dim=-1))
            def combine(parent,children,ok):
                mean=(children*ok[...,None]).sum(-2)/ok.sum(-1,keepdim=True).clamp_min(1)
                high=children.masked_fill(~ok[...,None],-1e3).amax(-2).masked_fill(~ok.any(-1)[...,None],0)
                return parent+self.msg(torch.cat([parent,mean,high],dim=-1))
            f=combine(v[:,:,0],v[:,:,1:7],valid[:,:,1:7])
            tree=v[:,:,7:].reshape(*x.shape[:2],6,7,self.width)
            child=tree[:,:,:,1:]; ok=mask[:,:,:,1:]
            if self.kind=='rewired':
                child=child.roll(1,2);ok=ok.roll(1,2)
            p=combine(tree[:,:,:,0],child,ok)
            b=combine(v[:,:,0],p,mask[:,:,:,0])
            def pool(z):return z.masked_fill(~valid[:,:,0,None],-1e3).amax(1,keepdim=True).expand_as(z)
            fused=torch.cat([f,b,v[:,:,0],pool(f),pool(b),bound.unsqueeze(-1)/12],-1)
        return (self.head(fused).squeeze(-1)-bound).masked_fill(~valid[:,:,0],-1e4)
