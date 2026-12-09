import argparse
import ctypes as C
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
class Features:
    def __init__(self,drill):
        sys.path.insert(0,str(drill))
        from prepare import transitions
        src=HERE/'dual.cpp'
        binary=Path(tempfile.gettempdir())/('arbcube-dual-'+hashlib.sha256(src.read_bytes()).hexdigest()[:16]+'.so')
        if not binary.exists():
            subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC',str(src),'-o',str(binary)],check=True)
        self.lib=C.CDLL(str(binary))
        def arr(t):return np.ctypeslib.ndpointer(dtype=t,flags='C_CONTIGUOUS')
        self.lib.init.argtypes=[arr(np.int32)]*2
        self.lib.observe.argtypes=[arr(np.uint64),arr(np.uint8),C.c_int,arr(np.uint8)]
        self.lib.init(*transitions(drill.parent))
    def __call__(self,keys,rules):
        keys=np.ascontiguousarray(keys,np.uint64)
        rules=np.ascontiguousarray(rules,np.uint8)
        x=np.empty((len(keys),6,49,2),np.uint8)
        self.lib.observe(keys,rules,len(keys),x)
        return x

def main(drill,out):
    f=Features(drill)
    out.mkdir(parents=True,exist_ok=True)
    for split in ['train','validation','test']:
        z=np.load(drill/'dataset'/f'{split}.npz')
        x=f(np.repeat(z['board'],4),np.tile(np.arange(4),len(z['board'])))
        assert np.array_equal(x[:,:,:7],z['x'].reshape(-1,6,7,2))
        np.savez_compressed(out/f'{split}.npz',x=x,y=z['y'].reshape(-1,6),board=z['board'])
        print(split,x.shape,flush=True)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--drill-dir',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    args=a.parse_args();main(args.drill_dir,args.out)
