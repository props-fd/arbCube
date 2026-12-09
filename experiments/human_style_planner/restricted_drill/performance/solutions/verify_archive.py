"""Independently check every archived rollout, including sources for two-ended solves."""
import argparse
import gzip
import json
from pathlib import Path
import sys
import numpy as np
from functools import lru_cache
from planner import INV,NAMES

def run(a):
    sys.path.insert(0,str(a.drill.parent/'solver'));from cube import GOAL,apply
    @lru_cache(maxsize=16384)
    def key_state(word):
        return apply(GOAL,[NAMES.index(m) for m in word.split()])
    @lru_cache(maxsize=250000)
    def valid(scramble,solution):
        return np.array_equal(apply(key_state(scramble),[NAMES.index(m) for m in solution.split()]),GOAL)
    files=rows=returned=0
    for folder in a.folders:
        for npz in sorted(folder.glob('*.npz')):
            tape=folder/(npz.stem+'.jsonl.gz')
            if not tape.exists():raise FileNotFoundError(tape)
            with np.load(npz) as z:
                b,g,d,ln=[z[k] for k in ('board','grammar','depth','length')]
            with gzip.open(tape,'rt') as f:
                n=0
                for i,line in enumerate(f):
                    item=json.loads(line)
                    assert int(item['board'])==int(b[i]) and item['grammar']==int(g[i])
                    assert int(item['shortest_length'])==int(d[i])
                    solution=item['solution'];scr=item['scramble'];grammar=int(g[i]);ref=item['optimal']
                    assert len(ref.split())==d[i] and valid(scr,ref)
                    if solution is not None:
                        refmoves=solution.split()
                        assert len(refmoves)==ln[i] and len(refmoves)>=d[i]
                        assert all(NAMES.index(m)%3!=1 or (grammar&(1<<(NAMES.index(m)//3))) for m in refmoves)
                        assert valid(scr,solution)
                        returned+=1
                    else:assert ln[i]<0
                    n+=1
                assert n==len(b)
                files+=1;rows+=n
    rec=dict(archives=files,total_rows=rows,returned_complete_solutions=returned,verified_all_54_stickers=True)
    print(json.dumps(rec));a.out.write_text(json.dumps(rec,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--drill',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('folders',nargs='+',type=Path);run(p.parse_args())
