from pathlib import Path
import sys,argparse
import numpy as np
from threadpoolctl import threadpool_limits
def main(a):
    sys.path.insert(0,str(a.src));from classical_live import init_symmetry_ceiling
    a.out.mkdir(exist_ok=True,parents=True)
    for kind,size in [('balanced','balanced'),('wide',3)]:
        fn=init_symmetry_ceiling(size)
        for name in ['validation','test','hard_val','hard_panel','confirmation']:
            z=np.load((a.drill/'dataset' if name in ('test','validation') else a.extra)/(name+'.npz'))
            board=z['board'];g=np.tile(np.arange(4),len(board));b=np.repeat(board,4);base=z['x'].reshape(-1,6,7,2)
            s=np.concatenate([fn(b[i:i+256],g[i:i+256],base[i:i+256]) for i in range(0,len(b),256)])
            np.save(a.out/(kind+'_rule__'+name+'.npy'),s.astype('f4'))
            print(kind,name,z['y'].reshape(-1,6)[np.arange(len(b)),s.argmax(1)].mean(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('src','out','drill','extra'):p.add_argument('--'+k,type=Path,required=True)
    with threadpool_limits(2):main(p.parse_args())
