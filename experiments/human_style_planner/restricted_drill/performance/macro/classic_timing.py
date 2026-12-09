"""Warm end-to-end CPU latency for the projection search and learned rankers."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from deeper import engine
from live import Policy
from classical import convert

def main(a):
    torch.set_num_threads(1)
    z=np.load(a.drill/'dataset/test.npz')
    n=a.bsize
    b=np.repeat(z['board'][:384],4);g=np.tile(np.arange(4,dtype='u1'),384)
    native=engine(a.drill);policy=Policy(a.drill,a.weights,a.baseline)
    fns={}
    for d in (4,5,6):
        def score(b,g,depth=d):
            tab=native(b,g,depth)
            return -convert(tab[:,:,0,0]+(.2 if depth==4 else 0)*tab[:,:,0,1],g)
        fns['classical_'+str(d)]=score
    for name in a.models:fns[name]=lambda b,g,k=name:policy(k,b,g)
    out={}
    for batch in n:
        span=32 if batch==1 else 10
        out[str(batch)]={}
        for k,f in fns.items():
            for _ in range(2):f(b[:batch],g[:batch])
            measurements=[]
            for _ in range(5):
                start=time.perf_counter()
                for i in range(span):f(b[i*batch:(i+1)*batch],g[i*batch:(i+1)*batch])
                measurements.append(1000*(time.perf_counter()-start)/(batch*span))
            out[str(batch)][k]=dict(median=float(np.median(measurements)),ms_per_case=measurements)
        print(batch,{k:v['median'] for k,v in out[str(batch)].items()},flush=True)
    a.out.write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('drill','weights','baseline','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--models',nargs='+',default=['typed'])
    p.add_argument('--bsize',nargs='+',type=int,default=[1,128])
    main(p.parse_args())
