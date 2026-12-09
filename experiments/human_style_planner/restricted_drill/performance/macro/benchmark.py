"""Matched warm CPU timing for batched lookahead and graph inference."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch

from deeper import engine
from extended import Extended
from live import Policy

def main(args):
    torch.set_num_threads(1)
    x=np.load(args.drill/'dataset'/'test.npz')
    b=np.repeat(x['board'][:384],4);g=np.tile(np.arange(4,dtype=np.uint8),384)
    model=Policy(args.drill,args.weights,args.baseline)
    native=engine(args.drill)
    results={}
    for batch in (1,128):
        endpoints=np.arange(24 if batch==1 else 8)*batch
        fns={f'classical_{i}':(lambda b,g,i=i:native(b,g,i)) for i in (4,5,6)}
        fns['graph_4']=lambda b,g:model('graph',b,g)
        fns['shared_4']=lambda b,g:model('shared',b,g)
        for name,f in fns.items():
            f(b[:batch],g[:batch])
            ts=[]
            for rep in range(3):
                start=time.perf_counter()
                for i in endpoints:f(b[i:i+batch],g[i:i+batch])
                ts.append(1000*(time.perf_counter()-start)/(batch*len(endpoints)))
            results[f'{name}_{batch}']=ts
            print(name,batch,np.median(ts),flush=True)
    args.out.write_text(json.dumps(results,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('drill','weights','baseline','out'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
