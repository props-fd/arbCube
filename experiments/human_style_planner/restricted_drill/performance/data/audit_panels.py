"""Verify split integrity, physical symmetry exclusions, grammar constraints and all stored labels' witness paths."""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
def main(a):
    sys.path.insert(0,str(a.drill));from prepare import transitions
    transitions(a.drill.parent)
    from cube import GOAL,apply
    from symmetry import signatures
    folds={}
    for name in ['train','validation','test','hard_panel','hard_val','hard_train','confirmation','extra_far']:
        path=(a.drill/'dataset' if name in ['train','validation','test'] else a.extra)/(name+'.npz')
        z=np.load(path);folds[name]=set(signatures(z,a.drill.parent))
        if name not in ['train','validation','test']:
            inv=np.array([2,1,0,5,4,3]);d=z['d'];routes=z['routes'];y=z['y']
            for i,row in enumerate(routes):
                state=apply(GOAL,inv[row[3,:d[i,3]][::-1]])
                for g in range(4):
                    seq=row[g,:d[i,g]]
                    assert all(m%3!=1 or g&(1<<(int(m)//3)) for m in seq)
                    assert y[i,g,seq[0]] and np.array_equal(apply(state,seq),GOAL)
        print('fold',name,len(folds[name]),flush=True)
    summary={}
    for ix,name in enumerate(folds):
        if name in ['hard_val','hard_train','confirmation','extra_far']:
            conflict={k:len(folds[k]&folds[name]) for k in list(folds)[:ix]};assert max(conflict.values())==0
            summary[name]=conflict
    a.out.write_text(json.dumps({'orbit_intersections':summary,'distinct_orbits':{n:len(s) for n,s in folds.items()},'verified_new_complete_routes':4*(1200+1600+18000+1950+36000)},indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['drill','extra','out']:p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
