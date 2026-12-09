"""Build the same macro tree features from disjoint, deeper full-cube splits."""
import argparse
from pathlib import Path
import numpy as np
from features import extractor

def main(a):
    extract=extractor(a.drill)
    a.out.mkdir(parents=True,exist_ok=True)
    for name,extra in [('train','hard_train'),('validation','hard_val'),('test','hard_panel')]:
        with np.load(a.base/(name+'.npz')) as old:
            fields={k:old[k] for k in ('x','y','d','board')}
        with np.load(a.hard/(extra+'.npz')) as new:
            boards=new['board']
            g=np.tile(np.arange(4,dtype='u1'),len(boards))
            x=extract(np.repeat(boards,4),g)
            additional={'x':x,'y':new['y'].reshape(-1,6),'d':new['d'].reshape(-1),'board':boards}
        for k in fields:
            fields[k]=np.concatenate([fields[k],additional[k]])
        np.savez_compressed(a.out/(name+'.npz'),**fields)
        print(name,len(fields['board']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('base','hard','out','drill'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
