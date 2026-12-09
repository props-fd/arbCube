"""Certify a fixed sample of deeper reference distances by independent sticker meet-in-the-middle search."""
from collections import deque
from pathlib import Path
import argparse
import json
import sys
import numpy as np
def main(a):
    sys.path.insert(0,str(a.drill_dir.parent/'solver'))
    from cube import GOAL,MOVES,apply
    # The table builder and verifier only share 54-sticker move semantics.
    def grow(start,moves,levels):
        seen={start:0};front=[start]
        for layer in range(1,levels+1):
            nxt=[]
            for b in front:
                z=np.frombuffer(b,dtype='u1')
                for m in moves:
                    key=z[MOVES[m]].tobytes()
                    if key not in seen:seen[key]=layer;nxt.append(key)
            front=nxt
        return seen
    zz=np.load(a.panel);rng=np.random.default_rng(915)
    choices=rng.choice(len(zz['board']),size=24,replace=False)
    records=[]
    for g in range(4):
        moves=[m for m in range(6) if m%3!=1 or g&(1<<(m//3))]
        d=zz['d'][choices,g].astype(int)
        half=int(np.max(d)//2);target=grow(np.array(GOAL,dtype='u1').tobytes(),moves,half)
        for i,k in enumerate(choices):
            # The inverse of the provided open-rule reference reaches the given board.
            inv=np.array([2,1,0,5,4,3]);route=zz['routes'][k,3,:zz['d'][k,3]]
            s=np.asarray(apply(GOAL,inv[route[::-1]]),dtype='u1').tobytes()
            reachable=grow(s,moves,max(0,d[i]-half))
            ref=min(v+target[key] for key,v in reachable.items() if key in target)
            assert ref==d[i],(g,k,ref,d[i])
            records.append([int(k),g,int(ref)])
    a.out.write_text(json.dumps({'certified':len(records),'sample':records},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--panel',type=Path,required=True);p.add_argument('--drill-dir',type=Path,required=True);p.add_argument('--out',type=Path,required=True);main(p.parse_args())
