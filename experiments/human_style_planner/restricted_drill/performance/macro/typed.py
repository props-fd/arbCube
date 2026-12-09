"""Macro move tree network with type-specific sibling messages."""
import torch
from torch import nn
from train_macro import MacroNet,SIZES,backup,commands

class Typed(MacroNet):
    def __init__(self,kind,width):
        super().__init__(kind,width)
        self.merges=nn.ModuleList([nn.Sequential(nn.Linear(width*5+1,width*2),
                                  nn.LayerNorm(width*2),nn.SiLU(),nn.Linear(width*2,width)) for _ in range(3)])
        self.edge=nn.Embedding(6,width)
        coords=[]
        for depth,size in enumerate(SIZES):
            idx=torch.arange(size)
            coords.append((idx//(size//2) ^ depth%2)*3+idx%3)
        self.register_buffer('coords',torch.cat(coords))
    def forward(self,x,g):
        x=x.long();c=self.cost[g]
        base,values=backup(x,c)
        v=x.float()
        stacked=torch.cat(values,1)
        z=torch.cat([(v-7)/4,(c-1)[:,:,None],((stacked-7)/4)[:,:,None],(v.amax(-1,keepdim=True)-7)/4,
                     (v.amin(-1,keepdim=True)-7)/4,(v[:,:,0:1]-v[:,:,1:2])/4],-1)
        obs=self.embed(x[:,:,0]*24+x[:,:,1])+self.local(z)+self.edge(self.coords)
        parts=obs.split(SIZES,1)
        child=parts[-1]
        for j in (2,1,0):
            sib=child.reshape(len(v),SIZES[j],3,self.width)
            if self.kind=='typed_rewired':
                sib=torch.stack([sib[:,:,k].roll(shift,1) for k,shift in enumerate((1,5,7))],2)
            inp=torch.cat([parts[j],sib.flatten(2),sib.amax(2),((values[j]-7)/4)[:,:,None]],-1)
            child=parts[j]+self.merges[j](inp)
        # Face id and grammar are given to the same matched heads in MacroNet.
        context=torch.cat([((base-9)/4)[:,:,None],((base-base.min(-1,keepdim=True).values)/3)[:,:,None],
                           ((base-base.mean(-1,keepdim=True))/3)[:,:,None],
                           torch.nn.functional.one_hot(g,4).float()[:,None,:3].expand(-1,6,-1),
                           torch.nn.functional.one_hot(self.action,6).float()[None].expand(len(x),-1,-1)],-1)
        est=commands(base+self.head(torch.cat([child,context],-1)).squeeze(-1),g)
        return -self.scale.exp().clamp(max=12)*est,est

if __name__=='__main__':
    import argparse
    from pathlib import Path
    import train_macro
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--models',nargs='+',default=['typed','typed_rewired'])
    p.add_argument('--epochs',type=int,default=12);p.add_argument('--width',type=int,default=24)
    p.add_argument('--batch',type=int,default=384);p.add_argument('--limit',type=int)
    p.add_argument('--seed',type=int,default=7321);p.add_argument('--device',default='mps')
    train_macro.MacroNet=Typed
    train_macro.main(p.parse_args())
