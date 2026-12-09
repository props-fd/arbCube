"""Compare live macro extraction and released CPU networks against stored predictions."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from live import Policy
def main(a):
    torch.set_num_threads(2)
    p=Policy(a.drill,a.weights,a.baseline)
    z=np.load(a.drill/'dataset'/'test.npz')
    g=np.tile(np.arange(4,dtype='u1'),96);b=np.repeat(z['board'][:96],4)
    x=p.extract(b,g)
    if a.data:
        ref=np.load(a.data/'test.npz')['x'][:len(x)]
        assert np.array_equal(ref,x)
    with np.load(a.weights/'predictions.npz') as pred:
        for k in a.models:
            q=p.score(k,x,g)
            remote=pred[k][:len(x)]
            sel=remote.argmax(1)
            margin=q.max(1)-q[np.arange(len(x)),sel]
            if margin.max()>.001:raise ValueError((k,margin.max()))
            print(k,len(x),'first-move mismatches',int((q.argmax(1)!=sel).sum()),'max discrepancy',float(margin.max()))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('drill','weights','baseline'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--data',type=Path)
    p.add_argument('--models',nargs='+',default=['typed','typed_rewired'])
    main(p.parse_args())
