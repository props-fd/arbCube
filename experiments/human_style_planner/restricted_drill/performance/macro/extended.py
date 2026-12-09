"""Evaluate extra macro moves by backing up the learned four-move value network."""
import argparse,json
from pathlib import Path
import sys,time
import numpy as np
import torch

from train_macro import MacroNet,backup
from classical import cost_for,convert,metrics
from scipy.special import logsumexp
from features import extractor

HERE=Path(__file__).resolve().parent

class Extended:
    def __init__(self,drill,weights,kind,device='cpu'):
        self.extract=extractor(drill)
        if kind.startswith('typed'):
            from typed import Typed
            self.net=Typed(kind,24).to(device).eval()
        else:
            self.net=MacroNet(kind,24).to(device).eval()
        self.net.load_state_dict(torch.load(weights/(kind+'.pt'),weights_only=True,map_location=device))
        sys.path.insert(0,str(drill))
        import prepare
        self.trans,root=prepare.transitions(drill.parent)
        self.goal=sum(int(r)<<(5*j) for j,r in enumerate(root))
        self.device=device
        self.kind=kind
        self.captures=[]
        # forward() projects ordered macro estimates to primitive commands; for
        # search we need the raw six macros (and their alternation constraint).
        (self.net.mlp if kind=='shared' else self.net.head).register_forward_hook(
            lambda module,inputs,output:self.captures.append(output.detach()))

    def step(self,boards,actions):
        nxt=np.zeros(len(boards),dtype=np.uint64)
        for p in range(11):
            dest=self.trans[p,actions,(boards>>(5*p))&31]
            nxt|=dest.astype(np.uint64)<<(5*p)
        return nxt

    @torch.inference_mode()
    def estimate(self,b,g):
        key=(b<<2)|g.astype('u8')
        unique,index=np.unique(key,return_inverse=True)
        v=[]
        for st in range(0,len(unique),512):
            u=unique[st:st+512]
            gram=(u&3).astype('u1')
            raw=self.extract(u>>2,gram)
            x=torch.as_tensor(raw,device=self.device)
            group=torch.as_tensor(gram,dtype=torch.long,device=self.device)
            self.captures.clear()
            self.net(x,group)
            base,_=backup(x,self.net.cost[group])
            v.append((base+self.captures[0].squeeze(-1)).cpu().numpy())
        return np.concatenate(v)[index]

    def query(self,b,g,extra):
        b=np.asarray(b,np.uint64);g=np.asarray(g,np.uint8)
        # Store each level. The first step has six alternatives, the next three.
        costs=cost_for(g)
        row=b
        val_at=[b]
        for i in range(extra):
            nc=6*3**i
            a=np.arange(nc)
            face=(a//(nc//2))^(i%2)
            move=np.tile(3*face+a%3,len(b))
            row=self.step(np.repeat(row,6 if i==0 else 3),move)
            val_at.append(row)
        if not extra:
            return -convert(self.estimate(b,g),g)
        n=6*3**(extra-1)
        v=self.estimate(row,np.repeat(g,n)).reshape(len(b),n,2,3)
        face=(np.arange(n)//(n//2))^(extra%2)
        # Compare only continuations on the face opposite the previous macro.
        v=np.where(face[np.newaxis,:,np.newaxis]==0,v[:,:,0,:],v[:,:,1,:]).min(-1)
        for j in range(extra-1,-1,-1):
            n=6*3**j
            v=np.where(val_at[j+1].reshape(len(b),n)==self.goal,0,v)+costs[j]
            if j:
                v=v.reshape(len(b),n//3,3).min(2)
        return -convert(v,g)

def main(args):
    torch.set_num_threads(args.threads)
    solver=Extended(args.drill,args.weights,args.kind,args.device)
    args.out.mkdir(parents=True,exist_ok=True)
    results={}
    pred={}
    for split in args.splits:
        f=args.panel if split=='hard' else args.drill/'dataset'/(split+'.npz')
        with np.load(f) as z:
            b=z['board']; y=z['y'].reshape(-1,6)
        bb=np.repeat(b,4);gg=np.tile(np.arange(4,dtype='u1'),len(b))
        for extra in args.extra:
            start=time.monotonic()
            # Large enough batch for sibling positions across nearby boards to
            # share an inference, bounded to fit local CPU and accelerator memory.
            q=np.concatenate([solver.query(bb[s:s+1024],gg[s:s+1024],extra) for s in range(0,len(bb),1024)])
            q *= float(solver.net.scale.exp().clamp(max=12).detach().cpu())
            k=f'{split}_{extra}'; pred[k]=q
            results[k]=dict(**metrics(q,y),seconds=time.monotonic()-start,correct=int(y[np.arange(len(y)),q.argmax(1)].sum()))
            print(k,results[k],flush=True)
            (args.out/'extension.json').write_text(json.dumps(results,indent=2))
            np.savez_compressed(args.out/'extension_predictions.npz',**pred)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('drill','weights','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--panel',type=Path)
    p.add_argument('--kind',default='graph')
    p.add_argument('--device',default='cpu');p.add_argument('--threads',type=int,default=3)
    p.add_argument('--splits',nargs='+',default=['validation','test'])
    p.add_argument('--extra',nargs='+',type=int,default=[0,1])
    main(p.parse_args())
