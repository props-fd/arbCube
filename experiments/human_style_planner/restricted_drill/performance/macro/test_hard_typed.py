"""Assess the typed macro network on old and fresh deeper scramble panels."""
import argparse,json
from pathlib import Path
import sys
import numpy as np
import torch

from paired import stats
from live import Policy
from classical import metrics
from deeper import engine
from classical import convert

def main(a):
    torch.set_num_threads(2)
    models=a.models
    pol=Policy(a.drill,a.weights,a.baseline)
    deep=engine(a.drill)
    results={}
    tensor={}
    for s,path in [('validation',a.drill/'dataset/validation.npz'),('test',a.drill/'dataset/test.npz'),('hard',a.hard)]:
        with np.load(path) as z:
            b=np.repeat(z['board'],4)
            g=np.tile(np.arange(4,dtype='u1'),len(b)//4)
            y=z['y']
        x=pol.extract(b,g)
        qs={}
        for k in models:
            qs[k]=np.concatenate([pol.score(k,x[i:i+384],g[i:i+384]) for i in range(0,len(b),384)])
        for d in (5,6):
            v=deep(b,g,d);qs[f'classical_{d}']=-2*convert(v[:,:,0,0],g)
        qs['graph']=qs[models[0]]
        results[s]=stats(y,qs)
        for k,v in qs.items():
            results[s][k]['ce']=metrics(v,y.reshape(-1,6))['ce'];tensor[s+'-'+k]=v
        print(s,[(k,round(v['acc'],4)) for k,v in results[s].items()],flush=True)
        a.out.mkdir(exist_ok=True,parents=True)
        (a.out/'assessment.json').write_text(json.dumps(results,indent=2))
        np.savez_compressed(a.out/'scores.npz',**tensor)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('drill','baseline','weights','out','hard'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--models',nargs='+',default=['typed','typed_rewired','boosted','classical'])
    main(p.parse_args())
