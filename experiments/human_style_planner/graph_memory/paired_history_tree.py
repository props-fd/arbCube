"""Paired athlete-level comparison of graph memory with history-aware trees on identical rows."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--memory",required=True,type=Path)
    p.add_argument("--trees",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    args=p.parse_args()
    memory=np.load(args.memory)
    trees=np.load(args.trees)
    for key in ("rows","athlete","direct_novel"):
        np.testing.assert_array_equal(memory[key],trees[key])
    athlete=memory["athlete"]
    n=len(np.unique(athlete))
    weight=np.random.default_rng(288).multinomial(n,np.full(n,1./n),size=8000)
    out={}
    for name,mask in (("all",np.ones(len(athlete),bool)),("novel_direct",memory["direct_novel"])):
        who=athlete[mask];counts=weight@np.bincount(who,minlength=n)
        pred=memory["graph"][mask]
        comparisons={}
        for other in ("tree","tree_counts","tree_context"):
            diff=pred.astype(float)-trees[other][mask]
            v=weight@np.bincount(who,diff,minlength=n)
            ok=counts>0
            comparisons[other]=dict(top1=float(trees[other][mask].mean()),delta=float(diff.mean()),
                                     ci95=np.quantile(v[ok]/counts[ok],[.025,.975]).tolist())
        out[name]=dict(n=int(mask.sum()),graph_top1=float(pred.mean()),comparisons=comparisons)
    args.out.write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    main()

