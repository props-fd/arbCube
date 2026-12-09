"""Paired architecture comparisons on the fixed official and independent endpoints."""
import argparse
from pathlib import Path
import json
import numpy as np
from rollout import paired, HERE


def assess(out):
    report={}
    for name in ("extra","fresh","official"):
        data=np.load(out/f"{name}_rollouts.npz")
        spec=json.loads((out/f"{name}_summary.json").read_text())
        lead=spec["primary"]; comp=data["groups"]
        models=list(spec["methods"])
        peak=spec["selected"]
        result={"chosen":peak,"primary":lead,"n":len(comp),"groups":len(set(comp)),"models":{}}
        hard=data["depth"]>=9
        for k in models:
            graph=data[lead+"_optimal"].astype(int); hit=data[k+"_optimal"].astype(int)
            a=data[lead+"_first"].astype(int); b=data[k+"_first"].astype(int)
            d=spec["methods"][k]
            result["models"][k]=dict(optimal=float(hit.mean()),first=float(b.mean()),
                reached=d["reached"]/d["n"], graph_minus_shortest=paired(graph-hit,comp),
                graph_minus_first=paired(a-b,comp),graph_only=int(((graph==1)&(hit==0)).sum()),
                other_only=int(((graph==0)&(hit==1)).sum()), hard_n=int(hard.sum()),
                hard_optimal=float(hit[hard].mean()), hard_delta=paired((graph-hit)[hard],comp[hard]))
        report[name]=result
    (out/"comparison.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=HERE/"results")
    assess(p.parse_args().out)
