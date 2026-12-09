"""Compare independently saved graph and classical correctness row by row."""
import argparse
import json
from pathlib import Path

import numpy as np


def main(graph_file,tree_file,out):
    with np.load(graph_file) as g, np.load(tree_file) as t:
        for key in ("rows","athlete","direct_novel"):
            np.testing.assert_array_equal(g[key],t[key])
        idx=t["athlete"].astype(int)
        people=np.arange(idx.max()+1)
        weights=np.random.default_rng(288).multinomial(len(people),np.full(len(people),1/len(people)),size=8000)
        result={}
        masks={"all":np.ones(len(idx),bool),"rotation_novel_direct":t["direct_novel"].astype(bool)}
        for name,mask in masks.items():
            actors=idx[mask];counts=np.bincount(actors,minlength=len(people));denom=weights@counts
            arms={};comparisons={}
            ref=g["physical"][mask].astype(float)
            arms["physical_graph"]=float(ref.mean())
            controls={**{"graph_"+key:g[key][mask] for key in ("rewired","original")},
                      **{key:t[key][mask] for key in ("tree","tree_counts","tree_context")}}
            for key,value in controls.items():
                arms[key]=float(value.mean())
                diff=ref-value
                boot=weights@np.bincount(actors,weights=diff,minlength=len(people))
                ok=denom>0
                comparisons[key]=[float(diff.mean()),*map(float,np.quantile(boot[ok]/denom[ok],[.025,.975]))]
            result[name]={"rows":int(mask.sum()),"athletes":int((counts>0).sum()),"top1":arms,
                          "physical_graph_minus_other":comparisons}
        out.write_text(json.dumps(result,indent=2)+"\n")
        print(json.dumps(result,indent=2))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graph",type=Path,required=True)
    p.add_argument("--tree",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    main(args.graph,args.tree,args.output)

