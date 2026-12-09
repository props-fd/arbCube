"""Extend training depth without sharing a board or symmetry orbit with either evaluation panel."""
import argparse
import ctypes as C
import hashlib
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
    if not so.exists():
        subprocess.run(['c++','-O3','-std=c++17','-fPIC','-shared','-I',str(drill),str(native),'-o',str(so)],check=True)
    lib=C.CDLL(str(so))
    tr,p=transitions(drill.parent)
    lib.setup_rules.argtypes=[INT,INT,C.c_int];lib.setup_rules(tr,p,13)
    lib.next_board.argtypes=[C.c_uint64,C.c_int];lib.next_board.restype=C.c_uint64
    lib.exact_new.argtypes=[C.c_uint64,C.c_int,C.c_int];lib.exact_new.restype=C.c_int
    lib.get_new.argtypes=[C.c_uint64,C.c_int,C.c_int,UINT,UINT];lib.get_new.restype=None
    lib.visited_observations.argtypes=[KEY,UINT,C.c_int,UINT]
    from cube import GOAL,apply
    goal=sum(int(v)<<(5*j) for j,v in enumerate(p));inv=np.array([2,1,0,5,4,3],dtype=int);swap=np.array([3,4,5,0,1,2])
    def orbit(moves):
        out=[]
        for ms in (moves,inv[moves],swap[moves],swap[inv[moves]]):
            key=goal
            for m in ms:key=lib.next_board(key,int(m))
            out.append(key)
        return out
    excluded=set()
    for f in [drill/'dataset'/n for n in ['train.npz','validation.npz','test.npz']]+[a.hard]+a.exclude:
        z=np.load(f);dd=z['d'];r=z['routes'];boards=z['board']
        for i,row in enumerate(r):
            group=orbit(inv[row[3,:dd[i,3]][::-1]]);assert group[0]==boards[i];excluded.update(group)
    rng=np.random.default_rng(a.seed);total=set(excluded)
    for split,num in ([(a.panel_name,a.val)] if a.panel_name else [('hard_val',a.val),('hard_train',a.train)]):
        rows=[]
        for depth in range(a.min_depth,a.max_depth+1):
            cnt=0
            while cnt<num:
                moves=rng.integers(3,size=depth)+3*((rng.integers(2)+np.arange(depth))%2)
                orb=orbit(moves)
                if total.intersection(orb):continue
                st=orb[0];d=lib.exact_new(st,3,depth)
                if d!=depth:continue
                ds=[lib.exact_new(st,g,24) for g in range(3)]+[d]
                if min(ds)<0:raise ValueError('Reference depth insufficient')
                y=np.zeros((4,6),'u1');tape=np.full((4,26),255,'u1')
                state=apply(GOAL,moves)
                for g in range(4):
                    lib.get_new(st,g,ds[g],y[g],tape[g])
                    assert y[g].any() and np.array_equal(apply(state,tape[g,:ds[g]]),GOAL)
                rows.append((st,ds,y,tape));total.update(orb);cnt+=1
            print(split,depth,cnt,flush=True)
        order=rng.permutation(len(rows));rows=[rows[i] for i in order]
        board=np.array([r[0] for r in rows],'u8');b=np.repeat(board,4);g=np.tile(np.arange(4,dtype='u1'),len(board));x=np.empty((len(b),6,7,2),'u1');lib.visited_observations(b,g,len(b),x)
        np.savez_compressed(a.out/(split+'.npz'),board=board,d=np.array([r[1] for r in rows],'u1'),x=x.reshape(-1,4,6,7,2),y=np.stack([r[2] for r in rows]),routes=np.stack([r[3] for r in rows]))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--drill-dir',type=Path,required=True);p.add_argument('--out',type=Path,default=HERE);p.add_argument('--hard',type=Path,default=HERE/'hard_panel.npz');p.add_argument('--min-depth',type=int,default=12);p.add_argument('--panel-name');p.add_argument('--max-depth',type=int,default=15);p.add_argument('--seed',type=int,default=411281);p.add_argument('--exclude',nargs='*',type=Path,default=[]);p.add_argument('--train',type=int,default=4500);p.add_argument('--val',type=int,default=400);main(p.parse_args())
