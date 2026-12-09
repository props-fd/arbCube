"""Choose disjoint official human starts from the reserved validation/test folds."""
import argparse
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from human_judge import canonical
from trajectory import BOARD,rollout,MOVE_NAMES
import numpy as np


def pick(rows, split, count):
    groups=defaultdict(list)
    for r in rows:
        if r['split']!=split:continue
        groups[r['athlete']].append(r)
    order=lambda s:hashlib.sha256(('matched-planner-v1|'+s).encode()).digest()
    keys=sorted(groups,key=order)
    for group in groups.values():group.sort(key=lambda r:order(r['id']))
    picked=[];seen=set()
    while len(picked)<count and keys:
        active=[]
        for key in keys:
            group=groups[key]
            while group:
                r=group.pop()
                if r['symmetry_key'] not in seen:break
            else:continue
            seen.add(r['symmetry_key'])
            human=canonical(r['actions'])
            assert np.array_equal(rollout(r['scramble_moves'],human)[-1],BOARD.goal_color)
            picked.append(dict(id=r['id'],athlete=key,competition_id=r.get('comp_wca_id') or r['competition'],
                        scramble_moves=r['scramble_moves'],scramble=' '.join(MOVE_NAMES[m] for m in r['scramble_moves']),
                        source=r['source'],human=human,explicit_rotations=r['explicit_rotations'],sub8=r['sub8'],
                        source_time_seconds=r['source_time_seconds']))
            if len(picked)==count:break
            if group:active.append(key)
        keys=active
    return picked


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('input');p.add_argument('official_ids')
    p.add_argument('out',type=Path);a=p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    allowed=set(json.load(open(a.official_ids)))
    with gzip.open(a.input,'rt') as f:
        cohort=[r for r in map(json.loads,f) if (r['id'].startswith('reconz-') and r['id'].split('-',1)[1] in allowed) or
                  (r['id'].startswith('cuberoot-') and r.get('comp_wca_id') and '-3-3-' in r['source'])]
    for split,N,stem in [('test',40,'human_benchmark'),('validation',24,'human_development')]:
        rows=pick(cohort,split,N)
        assert len(rows)==N
        (a.out/(stem+'.jsonl')).write_text(''.join(json.dumps(r)+'\n' for r in rows))
        print(stem,len(rows),len({r['athlete'] for r in rows}),len({r['competition_id'] for r in rows}))
if __name__=='__main__':main()
