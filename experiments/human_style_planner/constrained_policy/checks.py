"""Independently check exact auxiliary targets, archived paths and reported results."""
from pathlib import Path
import argparse
import ctypes
import json
import numpy as np
from data import build, GOAL_S, TRANS, IDS, ROOT
from cube import parse, apply, GOAL


def check(a):
    eng=build()
    rng=np.random.default_rng(195)
    probes=0
    for split in ("validation", "train", "extra", "official","fresh"):
        d=np.load(a.cache/f"{split}.npz");states=d["s"]
        for ix in rng.choice(len(states),40,replace=False):
            for m in rng.choice(18,3,replace=False):
                st=TRANS[IDS,m,states[ix]]
                mask=np.zeros(18,np.uint8)
                exact=eng.labels(np.ascontiguousarray(st),mask,ctypes.byref(ctypes.c_uint64()))
                assert exact==d["q"][ix,m]
                probes+=1
    report=json.loads((a.out/"comparison.json").read_text())
    counts={}
    for name in ("extra","official","fresh"):
        d=np.load(a.out/f"{name}_rollouts.npz")
        labels=np.load(a.cache/f"{name}.npz")
        n=len(d["states"]);checked=0
        for model,spec in report[name]["models"].items():
            st=d["states"].copy()
            path=d[model+"_path"]
            for step in path.T:
                used=step>=0
                st[used]=TRANS[IDS,step[used,None],st[used]]
            reached=(st==GOAL_S).all(1)
            assert np.array_equal(reached,d[model+"_reached"])
            opt=reached&((path>=0).sum(1)==d["depth"])
            assert np.array_equal(opt,d[model+"_optimal"])
            assert abs(spec["optimal"]-opt.mean())<1e-10
            first=labels["y"][np.arange(n),path[:,0]].astype(bool)
            assert np.array_equal(first,d[model+"_first"])
            checked+=n
        counts[name]=checked
    full=0
    with (a.out/"full_plans.jsonl").open() as f:
        for line in f:
            rec=json.loads(line)
            scr=list(parse(rec["scramble"]))
            for k,plan in rec["methods"].items():
                seq=list(parse(plan["full_solution"]))
                assert np.array_equal(apply(GOAL,scr+seq),GOAL)
                assert len(seq)==plan["turns"] and len(plan["instructions"])<=10
                full+=1
    result=dict(child_labels_crosschecked=probes,verified_rollouts=counts,full_solutions_replayed=full)
    print(result)
    (a.out/"audit.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,default=Path(__file__).resolve().parent/"results")
    check(p.parse_args())
