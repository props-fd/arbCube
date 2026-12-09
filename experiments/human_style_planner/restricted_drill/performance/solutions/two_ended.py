"""Run the same policy from the sampled board and its group inverse; validate the shorter route."""
import argparse
import gzip
from tapes import writing
import json
import sys
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from runtime import inference_bank as bank_for
from planner import INV,NAMES
from rollout import make_scorer,rollout

def main(a):
    sys.path.insert(0,str(a.drill));from hybrid_plan import bridge
    bank,goal=bank_for(a.drill);end=bridge(bank,goal,4);torch.set_num_threads(2)
    from cube import apply,GOAL
    with np.load(a.panel) as f:z={k:f[k] for k in ['board','d','routes']}
    key=np.empty(len(z['board']),np.uint64)
    for i,b in enumerate(z['board']):
        route=z['routes'][i,3,:z['d'][i,3]]
        state=goal;original=goal
        for m in route:state=bank.next_board(state,int(m))
        for m in INV[route[::-1]]:original=bank.next_board(original,int(m))
        assert int(b)==original
        key[i]=state
    reverse=np.repeat(key,4);b=np.repeat(z['board'],4);g=np.tile(np.arange(4,dtype=np.uint8),len(key));d=z['d'].ravel()
    out=a.out;out.mkdir(exist_ok=True,parents=True)
    def packed(word):
        return [NAMES.index(m) for m in word.split()] if word is not None else None
    def word(seq):
        return ' '.join(NAMES[int(m)] for m in seq) if seq is not None else None
    for name in a.methods:
        scorer=make_scorer(name,a)
        if a.forward and (a.forward/(name+'.jsonl.gz')).exists():
            with gzip.open(a.forward/(name+'.jsonl.gz'),'rt') as f:rows=[json.loads(l) for l in f]
            assert len(rows)==len(g) and all(i%4==r['grammar'] and int(r['board'])==b[i] for i,r in enumerate(rows))
            left=[packed(r['solution']) for r in rows];ql=np.array([r['decisions'] for r in rows])
        else:
            left,ql=rollout(bank,end,scorer,b,g,24)
        right,qr=rollout(bank,end,scorer,reverse,g,24)
        both=[];one=np.array([-1 if p is None else len(p) for p in left])
        for f,r in zip(left,right):
            q=None if r is None else INV[np.asarray(r,dtype=int)[::-1]].tolist()
            best=q if f is None or (q is not None and len(q)<len(f)) else f
            both.append(best)
        lens=np.array([-1 if p is None else len(p) for p in both])
        assert np.all((lens<0)|(lens>=d))
        with writing(out/(name+'.jsonl.gz')) as stream:
            for i,sol in enumerate(both):
                j=i//4;gr=i%4;scr=INV[z['routes'][j,3,:z['d'][j,3]][::-1]].tolist()
                if sol is not None:
                    assert all(m%3!=1 or gr&(1<<(m//3)) for m in sol)
                    assert np.array_equal(apply(GOAL,scr+sol),GOAL)
                stream.write(json.dumps(dict(board=str(b[i]),grammar=gr,scramble=word(scr),shortest_length=int(d[i]),
                         solution=word(sol),forward_solution=word(left[i]),inverse_board_solution=word(right[i]),
                         optimal=word(z['routes'][j,gr,:d[i]]),decisions=int(ql[i]+qr[i])))+'\n')
        rec=dict(cases=len(g),solved=int((lens>=0).sum()),shortest=int((lens==d).sum()),
            forward_shortest=int((one==d).sum()),mean_queries=float((ql+qr).mean()))
        print(name,rec,flush=True);(out/(name+'.json')).write_text(json.dumps(rec,indent=2)+'\n')
        np.savez_compressed(out/(name+'.npz'),board=b,grammar=g,depth=d,length=lens,decisions=ql+qr)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--drill',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--methods',nargs='+',required=True)
    for k in ['forward','pattern','pattern-weights','sym-weights','depth-controls','depth-weights','residual-weights','macro','macro-weights','dual-plugin','dual','dual-weights','selector','panel']:p.add_argument('--'+k,type=Path)
    with threadpool_limits(2):main(p.parse_args())
