"""Rebuild all validation/test samples of the timed comparisons and audit disjointness."""
import argparse
import json
from pathlib import Path
from train import HERE,ROOT,engine,key

def main(root):
    cube=engine(root)("3333")
    from puzzle import color_string,sample
    fit=set((HERE/"results/fitting_ids_4d.txt").read_text().split())
    def words(name):
        return {json.loads(s)["start"] for s in (HERE/"results"/f"{name}_paths.jsonl").read_text().splitlines()}
    used=set.union(*[words(s) for s in ("val","test","confirmation")])
    groups={}
    for desc,seed,n in [("timed_val",2487228,12),("timed",14579903,64),("compact_val",593147,16),("compact_budget",180413,128),("replication",57183021,128)]:
        group=set()
        for depth in (8,10,12):
            ct=0
            for s,_ in sample(cube,depth,n+64,seed):
                state=color_string(s)
                if key(s) in fit or state in used:continue
                group.add(state);used.add(state);ct+=1
                if ct==n:break
            assert ct==n
        if not desc.endswith("_val"):
            assert group==words(desc),desc
        groups[desc]=len(group)
    print(groups)
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=ROOT)
    main(p.parse_args().repo.resolve())
