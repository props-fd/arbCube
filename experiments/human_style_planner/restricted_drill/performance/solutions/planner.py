"""Evaluate a fixed-width search with an exact four-command endgame on full sticker boards."""
import argparse
import ctypes as C
from functools import partial
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from scipy.special import logsumexp

HERE=Path(__file__).resolve().parent
NAMES=("U","U2","U'","R","R2","R'")
INV=np.array([2,1,0,5,4,3])
WIDTHS=(1,8)
# Choose on the first 64 validation boards; the test panel begins after previous full-solve work.
VALID=slice(0,64)
TEST=slice(192,448)
# Constraints of native-distance gate: near-goal return to unbiased classical scores.
VALUE_CONFIGS=[('value',0.0),('value',0.25),('value',0.75),('value_gated',0.25)]
POLICY_CONFIGS=[('prior',0.0),('prior',0.25),('prior',0.75),('prior_gated',0.75)]
def get_obs(bank,keys,grammar):
    x=np.empty((len(keys),6,7,2),np.uint8); b=np.asarray(keys,np.uint64);g=np.asarray(grammar,np.uint8)
    bank.visited_observations(b,g,len(b),x)
    nxt=np.empty((len(b),6),np.uint64)
    bank.successors(b,len(b),nxt)
    return x,nxt
class Observer:
    def __init__(self,bank,scorer):
        self.bank,self.scorer=bank,scorer
        self.mem={}
    def query(self,states,grammar):
        wanted=list(zip(states,grammar))
        keys=list(dict.fromkeys(k for k in wanted if k not in self.mem))
        if keys:
            for start in range(0,len(keys),512):
                part=keys[start:start+512]
                b=np.array([s for s,g in part],np.uint64); gr=np.array([g for s,g in part],np.uint8)
                x,nxt=get_obs(self.bank,b,gr)
                root=x[:,:,0]
                h=root.max(-1).astype('f4')
                rb=1+x[:,:,1:].max(-1).min(-1).astype('f4')
                two=np.maximum(h,rb)
                two[h==0]=0
                values,score=self.scorer(b,gr,x)
                mask=root[:,:,0]!=255
                log=np.where(mask,score,-1e6)
                nll=(logsumexp(log,axis=1,keepdims=True)-log).astype('f4')
                # Native two-turn baseline used for the near-goal gate across all scorers.
                classic=-2*(two+0.25*root.mean(-1))
                classic=np.where(mask,classic,-1e6)
                cnll=(logsumexp(classic,axis=1,keepdims=True)-classic).astype('f4')
                for i,k in enumerate(part):
                    self.mem[k]=(nxt[i].copy(),h[i],two[i],values[i],nll[i],cnll[i])
        return [self.mem[k] for k in wanted]
def search(obs,endgame,boards,grammar,mode,weight,width,cap=24):
    starts=list(map(int,boards));n=len(starts)
    done=[None]*n; counters=np.zeros(n,int)
    paths=[[(s,(),0.)] for s in starts]
    seen=[{s} for s in starts]
    for dep in range(cap):
        ids=[(i,s,p,v) for i,ps in enumerate(paths) for s,p,v in ps]
        if not ids:break
        data=obs.query([s for i,s,p,v in ids],[int(grammar[i]) for i,s,p,v in ids])
        cand=[{} for _ in starts]; terminals=[[] for _ in starts]
        for (i,s,past,cumulative),(nb,h,two,val,nll,cnll) in zip(ids,data):
            counters[i]+=1
            near=mode.endswith('gated') and 1+h.min()<=6
            local_nll=cnll if near else nll
            geom=two if near or not mode.startswith('value') else val
            if mode=='policy': geom=np.zeros_like(two)
            table=endgame[int(grammar[i])]
            for m in np.flatnonzero(h<255):
                k=int(nb[m]); path=(*past,int(m)); cost=cumulative+float(local_nll[m])
                suffix=table.get(k)
                if suffix is not None:
                    if len(path)+len(suffix)<=cap: terminals[i].append((len(path)+len(suffix),cost,path+suffix))
                    continue
                if k in seen[i]:continue
                key=(float(geom[m])+weight*cost,cost,path)
                if k not in cand[i] or key<cand[i][k]:cand[i][k]=key
        paths=[]
        for i,c in enumerate(cand):
            if terminals[i]: done[i]=min(terminals[i])[2]
            take=[] if done[i] is not None else sorted(c.items(),key=lambda a:(a[1][0],a[1][1],a[0]))[:width]
            paths.append([(k,rec[2],rec[1]) for k,rec in take]); seen[i].update(k for k,rec in take)
    return done,counters
def evaluate(a):
    sys.path.insert(0,str(a.drill))
    from hybrid_plan import bridge
    from evaluate import load_models,freeze
    from runtime import inference_bank as bank_for
    from value_train import DistanceNet
    torch.set_num_threads(2)
    bank,goal=bank_for(a.drill); suffix=bridge(bank,goal,4)
    from cube import GOAL,apply
    loaders=load_models(a.drill/'results',freeze(a.drill/'results'))
    result=a.out;result.mkdir(exist_ok=True,parents=True)
    for name in a.methods:
        if name.startswith('value_'):
            q=torch.load(a.nets/(name[6:]+'.pt'),weights_only=True)
            net=DistanceNet(q['kind'],q['width']);net.load_state_dict(q['params']);net.eval()
            def scorer(b,g,x):
                with torch.inference_mode():v=net(torch.tensor(x)).numpy()
                return v,-2*v
            configs=VALUE_CONFIGS
        elif name.startswith('piece_'):
            sys.path.insert(0,str(a.piece_dir));from model import init_policy
            fn=init_policy(a.piece_weights/(name[6:]+'.pt'))
            def scorer(b,g,x):
                logits=fn(b,g,x)
                return x[:,:,0].max(-1),logits
            configs=POLICY_CONFIGS
        elif a.plugin:
            spec=importlib.util.spec_from_file_location('custom_policy',a.plugin)
            plug=importlib.util.module_from_spec(spec);spec.loader.exec_module(plug)
            scorer,configs=plug.init(name,a)
        else:
            fn=loaders[name]
            def scorer(b,g,x):
                return x[:,:,0].max(-1),fn(x)
            configs=POLICY_CONFIGS
        summary={};allrows=[]
        for fold,sl in [('validation',VALID),('test',TEST)]:
            if a.validation_only and fold=='test':continue
            data=np.load(a.drill/'dataset'/(fold+'.npz'))
            z={k:data[k][sl] for k in ['board','d','routes']}
            n=len(z['board']);bs=np.repeat(z['board'],4);gr=np.tile(np.arange(4),n);d=z['d'].ravel()
            obs=Observer(bank,scorer)
            for width in WIDTHS:
                chosen=[]; best=None
                trials=configs if fold=='validation' else [summary['validation'+str(width)]['pick']]
                for mode,w in trials:
                    st=time.monotonic()
                    paths,ex=search(obs,suffix,bs,gr,mode,w,width)
                    ln=np.array([-1 if s is None else len(s) for s in paths]); assert np.all((ln<0)|(ln>=d))
                    rec=dict(mode=mode,weight=w,shortest=int((ln==d).sum()),solved=int((ln>=0).sum()),nodes=float(ex.mean()))
                    chosen.append(rec)
                    print(name,fold,width,rec,'sec',round(time.monotonic()-st,1),flush=True)
                    key=(rec['shortest'],rec['solved'],-rec['nodes'])
                    if best is None or key>best[0]:best=(key,(mode,w))
                summary[fold+str(width)]={'pick':best[1],'trials':chosen,'cases':len(d)}
                if fold=='test':
                    for i,p in enumerate(paths):
                        j=i//4; g=i%4
                        scr=INV[z['routes'][j,3,:z['d'][j,3]][::-1]]
                        ref=z['routes'][j,g,:d[i]].tolist()
                        assert np.array_equal(apply(GOAL,[*scr,*ref]),GOAL)
                        if p is not None:
                            assert all(m%3!=1 or g&(1<<(m//3)) for m in p)
                            assert np.array_equal(apply(GOAL,[*scr,*p]),GOAL)
                        word=lambda moves:' '.join(NAMES[t] for t in moves)
                        allrows.append(dict(board=str(bs[i]),grammar=g,width=width,index=TEST.start+j,
                            scramble=word(scr),reference=word(ref),solution=word(p) if p is not None else None,
                            optimal_length=int(d[i]),shortest=ln[i]==d[i] and True or False,expanded=int(ex[i])))
            del obs
        (result/(name+'.json')).write_text(json.dumps(summary,indent=2)+'\n')
        if allrows:
            with (result/(name+'_paths.jsonl')).open('w') as f:
                for row in allrows:f.write(json.dumps(row)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--drill',type=Path,required=True);p.add_argument('--nets',type=Path,default=HERE/'nets')
    p.add_argument('--out',type=Path,default=HERE/'results');p.add_argument('--methods',nargs='+',default=['classical','boost','shared','graph'])
    p.add_argument('--piece-dir',type=Path);p.add_argument('--piece-weights',type=Path)
    p.add_argument('--plugin',type=Path);p.add_argument('--validation-only',action='store_true')
    evaluate(p.parse_args())
