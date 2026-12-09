"""Return the shortest discovered complete route under a fixed parent-expansion budget."""
import argparse
import gzip
from tapes import writing
import heapq
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
from runtime import inference_bank as bank_for
from planner import get_obs,INV,NAMES
from rollout import make_scorer

class ScoreCache:
    def __init__(self,bank,hand,model):
        self.bank,self.hand,self.model=bank,hand,model
        self.seen={}
    def __call__(self,b,g):
        keys=list(zip(b,g)); miss=list(dict.fromkeys(k for k in keys if k not in self.seen))
        for j in range(0,len(miss),512):
            group=miss[j:j+512]
            bb=np.array([k[0] for k in group],np.uint64);gg=np.array([k[1] for k in group],np.uint8)
            x,nxt=get_obs(self.bank,bb,gg); bound=-self.hand(bb,gg,x)
            # Add the validation-chosen heuristic as a state ordering. Since it can
            # exceed true distance, a separate admissible lower bound handles pruning.
            q=-bound if self.model is None else self.model(bb,gg,x)
            mask=x[:,:,0,0]!=255
            log=np.where(mask,q,-1e5);cost=logsumexp(log,1,keepdims=True)-log
            lh=x[:,:,0].max(-1)
            for i,k in enumerate(group):self.seen[k]=(nxt[i],lh[i],bound[i],cost[i])
        return [self.seen[k] for k in keys]
def search(obs,ends,st,g,w,tables,limit):
    n=len(st)
    best=[{int(b):0} for b in st]; front=[[(0.,0.,0,int(b),())] for b in st]
    found=[None]*n;expanded=np.zeros(n,int);counter=np.zeros(n,int)
    snapshots={}
    for t in range(max(tables)):
        batch=[]
        for i,heap in enumerate(front):
            while heap:
                _,pc,_,b,p=heapq.heappop(heap)
                if best[i].get(b)!=len(p):continue
                if found[i] is not None and len(p)>=len(found[i])-1:continue
                batch.append((i,b,p,pc));expanded[i]+=1;break
        if batch:
            responses=obs([v[1] for v in batch],[int(g[v[0]]) for v in batch])
            for (i,b,p,pc),(nb,lb,bound,cost) in zip(batch,responses):
                d=len(p)+1;table=ends[int(g[i])]
                for m in np.flatnonzero(lb<255):
                    state=int(nb[m]); suffix=table.get(state)
                    if suffix is not None:
                        if d+len(suffix)<=limit and (found[i] is None or d+len(suffix)<len(found[i])):
                            found[i]=p+(int(m),)+suffix
                        continue
                    if d+int(lb[m])>limit or (found[i] is not None and d+int(lb[m])>=len(found[i])):continue
                    if best[i].get(state,1000)<=d:continue
                    best[i][state]=d
                    child=p+(int(m),);candidate=pc+float(cost[m]); counter[i]+=1
                    pq=d+float(bound[m])+w*candidate
                    heapq.heappush(front[i],(pq,candidate,int(counter[i]),state,child))
        if t+1 in tables: snapshots[t+1]=(list(found),expanded.copy())
    return snapshots
def measure(paths,ex,d):
    lengths=np.array([-1 if p is None else len(p) for p in paths])
    assert np.all((lengths<0)|(lengths>=d))
    return {'shortest':int((lengths==d).sum()),'solved':int((lengths>=0).sum()),'evaluated':len(ex),'expanded':float(ex.mean())}
def run(a):
    sys.path.insert(0,str(a.drill));from hybrid_plan import bridge
    bank,goal=bank_for(a.drill);ends=bridge(bank,goal,4);torch.set_num_threads(2)
    from cube import GOAL,apply
    a.out.mkdir(exist_ok=True,parents=True)
    for model in a.methods:
        hand=make_scorer(a.classical,a)
        fn=None if model==a.classical else make_scorer(model,a)
        summary={};winners={}
        for split,source,take in [('validation',a.development or a.drill/'dataset'/'validation.npz',128 if a.development else 64),('harder',a.panel,len(np.load(a.panel)['board']))]:
            with np.load(source) as f:z={k:f[k][:take] for k in ['board','routes','d']}
            st=np.repeat(z['board'],4);gr=np.tile(np.arange(4,dtype=np.uint8),len(z['board']));d=z['d'].ravel()
            obs=ScoreCache(bank,hand,fn);attempts={};tapes={}
            candidates=[0,.25,.75,1.5,3.] if split=='validation' else list(set(winners.values()))
            for weight in candidates:
                t0=time.monotonic()
                # Chunk starts so that search queues do not exceed the working memory budget.
                batches=[(st[i:i+256],gr[i:i+256]) for i in range(0,len(st),256)]
                merged={b:([],[]) for b in a.budgets}
                for state,rule in batches:
                    rec=search(obs,ends,state,rule,weight,a.budgets,24)
                    for cap,(paths,ex) in rec.items():merged[cap][0].extend(paths);merged[cap][1].extend(ex)
                for cap,(paths,ex) in merged.items():
                    ex=np.array(ex);metrics=measure(paths,ex,d)
                    attempts.setdefault(cap,[]).append({'weight':weight,**metrics})
                    if split!='validation' and winners[cap]==weight:tapes[cap]=(paths,ex)
                print(model,split,weight,{c:attempts[c][-1]['shortest'] for c in a.budgets},round(time.monotonic()-t0,1),flush=True)
            if split=='validation':
                winners={c:max(arr,key=lambda r:(r['shortest'],r['solved'],-r['expanded']))['weight'] for c,arr in attempts.items()}
            summary[split]=attempts
            for cap,(paths,ex) in tapes.items():
                lens=np.array([-1 if p is None else len(p) for p in paths])
                np.savez_compressed(a.out/(model+'_'+str(cap)+'.npz'),board=st,grammar=gr,depth=d,length=lens,decisions=ex)
                with writing(a.out/(model+'_'+str(cap)+'.jsonl.gz')) as fout:
                    for i,p in enumerate(paths):
                        j=i//4;gg=i%4
                        scr=INV[z['routes'][j,3,:z['d'][j,3]][::-1]].tolist()
                        ref=z['routes'][j,gg,:d[i]].tolist()
                        if p is not None:
                            assert all(m%3!=1 or gg&(1<<(m//3)) for m in p)
                            assert np.array_equal(apply(GOAL,[*scr,*p]),GOAL)
                        word=lambda ms:' '.join(NAMES[m] for m in ms)
                        fout.write(json.dumps(dict(board=str(st[i]),grammar=gg,scramble=word(scr),optimal=word(ref),solution=None if p is None else word(p),shortest_length=int(d[i]),expanded=int(ex[i])))+'\n')
        summary['selected_weights']=winners
        (a.out/(model+'.json')).write_text(json.dumps(summary,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--drill',type=Path,required=True);p.add_argument('--pattern',type=Path,required=True)
    p.add_argument('--sym-weights',type=Path);p.add_argument('--depth-weights',type=Path);p.add_argument('--depth-controls',type=Path);p.add_argument('--classical',default='sym_classical');p.add_argument('--development',type=Path);p.add_argument('--out',type=Path,required=True);p.add_argument('--panel',type=Path,required=True)
    p.add_argument('--budgets',type=int,nargs='+',default=[32]);p.add_argument('--methods',nargs='+',default=['sym_classical','sym_graph','sym_shared','sym_rewired'])
    with threadpool_limits(2):run(p.parse_args())
