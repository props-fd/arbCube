"""Write reproducible board-ordered scores for a cross-model comparison."""
from pathlib import Path
import argparse
import numpy as np
import torch
from live import Policy

def main(a):
    torch.set_num_threads(2)
    scorer=Policy(a.drill,a.weights,a.baseline)
    paths=[('validation',a.drill/'dataset/validation.npz'),('test',a.drill/'dataset/test.npz'),
           ('hard_val',a.hard/'hard_val.npz'),('hard',a.hard/'hard_panel.npz'),('confirmation',a.hard/'confirmation.npz')]
    a.out.mkdir(exist_ok=True,parents=True)
    for panel,f in paths:
        with np.load(f) as z:
            boards=z['board'];y=z['y']
        b=np.repeat(boards,4);g=np.tile(np.arange(4,dtype='u1'),len(boards))
        x=scorer.extract(b,g)
        p={}
        for kind in a.models:
            p[kind]=np.concatenate([scorer.score(kind,x[i:i+384],g[i:i+384]) for i in range(0,len(x),384)])
        np.savez_compressed(a.out/(panel+'.npz'),board=boards,y=y,**p)
        print(panel,{k:round(float(y.reshape(-1,6)[np.arange(len(b)),v.argmax(1)].mean()),4) for k,v in p.items()},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('drill','weights','baseline','hard','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--models',nargs='+',required=True)
    main(p.parse_args())
