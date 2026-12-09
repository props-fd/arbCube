"""Describe and compare complete plans on the original 240 official starts."""
import argparse
from pathlib import Path
import json
import itertools
import sys
from hashlib import sha256
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "extension_benchmark"))
from score import score_method, load, summarize


def read(path):
    return [json.loads(r) for r in path.read_text().splitlines()]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "original_comparison.json")
    args=p.parse_args()
    torch.set_num_threads(1)
    cases=read(ROOT / "data/wca_benchmark.jsonl")
    judge=load(ROOT / "assessment/results/style_judge.pt")
    data={}
    for path in sorted((HERE/"original").glob("*.jsonl")):
        data[path.stem]=score_method(path,cases,judge)
    summary={}
    for m,rows in data.items():
        raw=read(HERE/"original"/(m+".jsonl"))
        summary[m]={**summarize(rows), "emitted_style":float(np.mean([r["judge_emitted"] for r in rows])),
                    "reduced_htm":float(np.mean([r["htm_reduced"] for r in rows])),
                    "candidate_count":float(np.mean([r["candidate_count"] for r in raw]))}
    counts=np.random.default_rng(638548).multinomial(len(cases),np.full(len(cases),1/len(cases)),size=8000)
    comparisons={}
    for left,right in itertools.combinations(sorted(data),2):
        d={}
        for key in ("judge", "judge_emitted", "htm", "seconds", "bd_best_fixed_grip", "reorientation_proxy"):
            delta=np.array([a[key]-b[key] for a,b in zip(data[left],data[right])])
            interval=np.quantile(counts@delta/len(delta),(.025,.975))
            d[key]=[float(delta.mean()),*interval.tolist()]
        comparisons[left+" minus "+right]=d
    args.out.write_text(json.dumps(dict(metrics=summary,paired=comparisons,
        manifest_sha256=sha256((ROOT/"data/wca_benchmark.jsonl").read_bytes()).hexdigest()),indent=2)+"\n")
    for k,v in summary.items():print(k,v["solved"],round(v["judge"],4),round(v["emitted_style"],4),round(v["htm"],2),round(v["p50_seconds"],4))

if __name__=="__main__":
    main()
