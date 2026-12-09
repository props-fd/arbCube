"""Freeze network checkpoints on validation cross-entropy before scoring the new scrambles."""
import argparse
import json
from pathlib import Path
from rollout import HERE, select


def freeze(out):
    required=["leaf_rewired_24_1_311","leaf_graph_40_1_311","leaf_graph_24_1_311",
              "rewired_24_1_311","leaf_sorted_48_1_311","leaf_classical"]
    if not all((out/(name+".json")).exists() for name in required):
        raise RuntimeError("Complete all declared architecture and baseline fits first.")
    picked=select(out)
    losses={}
    for family,name in picked.items():
        record=json.loads((out/(name+".json")).read_text())
        losses[family]=min(epoch["nll"] for epoch in record["validation"])
    primary=min(["graph","leaf_graph"],key=losses.get)
    result=dict(primary=primary,selected=picked,rank_nll=losses)
    (out/"frozen_selection.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE/"results")
    print(freeze(p.parse_args().out))
