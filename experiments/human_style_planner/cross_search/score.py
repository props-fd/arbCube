"""Compare extended cross candidates against identical scorers on the original 240."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "extension_benchmark"))
from score import load, score_method, summarize

def main():
    torch.set_num_threads(1)
    starts=[json.loads(s) for s in (ROOT/"data/wca_benchmark.jsonl").read_text().splitlines()]
    judge=load(ROOT/"assessment/results/style_judge.pt")
    original=ROOT/"extension_benchmark/original/results"
    paths={"short_piece":HERE/"results/short_piece.jsonl","short_tree":HERE/"results/short_tree.jsonl",
           "cubie_graph":original/"cubie_graph.jsonl","boosted":original/"boosted.jsonl",
           "markov":original/"markov.jsonl","rule":original/"rule.jsonl"}
    comparisons=[("short_piece","cubie_graph"),("short_tree","boosted"),("short_piece","short_tree"),("short_piece","markov"),("short_piece","rule")]
    for name in ("combined_piece","combined_rewired","combined_tree","combined_prior","combined_piece_tree"):
        file=HERE / "results" / (name+".jsonl")
        if file.exists():
            paths[name]=file
    for name in ("short_piece","combined_rewired","combined_tree","combined_prior","combined_piece_tree","rule"):
        if "combined_piece" in paths and name in paths:
            comparisons.append(("combined_piece",name))
    values={name:score_method(path,starts,judge) for name,path in paths.items()}
    summary={}
    for name,rows in values.items():
        summary[name]=summarize(rows)
        summary[name]["judge_emitted"]=float(np.mean([r["judge_emitted"] for r in rows]))
        summary[name]["htm_reduced"]=float(np.mean([r["htm_reduced"] for r in rows]))
    weights=np.random.default_rng(22402).multinomial(len(starts), np.full(len(starts),1/len(starts)),size=4000)
    intervals={}
    for left,right in comparisons:
        metrics={}
        for metric in ("judge","htm","reorientation_proxy","bd_best_fixed_grip"):
            delta=np.array([a[metric]-b[metric] for a,b in zip(values[left],values[right])])
            metrics[metric]=[float(delta.mean()),*np.quantile(weights@delta/len(starts),[.025,.975]).tolist()]
        intervals[f"{left} minus {right}"]=metrics
    (HERE/"summary.json").write_text(json.dumps({"models":summary,"paired":intervals},indent=2))
    with (HERE/"per_solve.csv").open("w") as f:
        cols=["id","method","judge","judge_emitted","htm","htm_reduced","instructions","seconds","bd_best_fixed_grip","reorientation_proxy"]
        w=csv.DictWriter(f,fieldnames=cols,extrasaction="ignore");w.writeheader()
        for name in values:w.writerows(values[name])
    print({m:[v["htm"],v["judge"]] for m,v in summary.items()})

if __name__=="__main__": main()
