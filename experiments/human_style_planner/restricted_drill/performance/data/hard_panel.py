"""Generate new, deeper board-stratified test cases and exact, sticker-replayed solutions."""
import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
HERE=Path(__file__).resolve().parent
def main(a):
    drill=a.drill_dir
    sys.path.insert(0,str(drill))
    from prepare import transitions,INT,UINT,KEY
    native=HERE/'deeper_labels.cpp'
    name=hashlib.sha256(native.read_bytes()+(drill/'restriction.cpp').read_bytes()).hexdigest()[:16]
    so=Path(tempfile.gettempdir())/('arbcube-deeper-labels-'+name+'.so')
    if not so.exists():subprocess.run(['c++','-O3','-std=c++17','-fPIC','-shared','-I',str(drill),str(native),'-o',str(so)],check=True)
    lib=C.CDLL(str(so));lib.setup_rules.argtypes=[INT,INT,C.c_int]
    tr,p=transitions(drill.parent);lib.setup_rules(tr,p,13)
    lib.next_board.argtypes=[C.c_uint64,C.c_int];lib.next_board.restype=C.c_uint64
    lib.get_new.argtypes=[C.c_uint64,C.c_int,C.c_int,UINT,UINT];lib.get_new.restype=None
    lib.exact_new.argtypes=[C.c_uint64,C.c_int,C.c_int];lib.exact_new.restype=C.c_int
    lib.visited_observations.argtypes=[KEY,UINT,C.c_int,UINT]
    from cube import GOAL,apply
    used=set();rows=[]
    starts={int(s) for nm in ['train','validation','test'] for s in np.load(drill/'dataset'/f'{nm}.npz')['board']}
    rng=np.random.default_rng(20261209);goal=sum(int(v)<<(5*j) for j,v in enumerate(p))
    # Each open-grammar distance receives the same number, independent of model behavior.
    for depth in [12,13,14]:
        cnt=0
        while cnt<a.per_depth:
            n=depth
            moves=rng.integers(3,size=n)+3*((rng.integers(2)+np.arange(n))%2)
            st=goal
            for m in moves:st=lib.next_board(st,int(m))
            if st in used or st in starts:continue
            d=lib.exact_new(st,3,depth)
            if d!=depth:continue
            ds=[lib.exact_new(st,g,22) for g in range(3)]+[d]
            if min(ds)<0:raise ValueError('Reference cap too small')
            y=np.zeros((4,6),'u1');routes=np.full((4,24),255,'u1')
            state=apply(GOAL,moves)
            for g in range(4):
                lib.get_new(st,g,ds[g],y[g],routes[g])
                assert y[g].any() and np.array_equal(apply(state,routes[g,:ds[g]]),GOAL)
            sc=np.full(14,255,'u1');sc[:n]=moves
            rows.append((st,ds,y,routes,sc));used.add(st);cnt+=1
        print('finished depth',depth,flush=True)
    board=np.array([r[0] for r in rows],'u8');d=np.array([r[1] for r in rows],'u1')
    b=np.repeat(board,4);g=np.tile(np.arange(4,dtype='u1'),len(board));x=np.empty((len(b),6,7,2),'u1')
    lib.visited_observations(b,g,len(b),x)
    np.savez_compressed(a.out,board=board,d=d,x=x.reshape(-1,4,6,7,2),y=np.stack([r[2] for r in rows]),routes=np.stack([r[3] for r in rows]),scramble=np.stack([r[4] for r in rows]))
    print('max restricted distance',d.max(),d.shape,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--drill-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--per-depth',type=int,default=400);main(p.parse_args())
