"""Replay a held-view GPU-trained policy or its comparators on identical competition starts."""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"temporal_planner"))
from beam import ContextGuide, generate, CrossOracle, FixedFramePrior, jsonlines, verify
from full_plans import load, score, canonical
from cube import GOAL, apply, parse

NAMES=("track","permuted_track","history_tree","hybrid_tree","memory","pca_memory")


def open_model(name):
    if name in ("memory","pca_memory"):
        sys.path.insert(0,str(ROOT/"graph_memory"))
        from memory_policy import MemoryPolicy
        return MemoryPolicy(ROOT,ROOT/"graph_memory/results",arm="graph" if name=="memory" else "classical")
    if name in ("track","permuted_track"):
        sys.path.insert(0,str(ROOT/"piece_tracks"))
        from track_policy import TrackPolicy
        arm="physical" if name=="track" else "rewired"
        return TrackPolicy(ROOT,ROOT/"piece_tracks/results",arm=arm)
    sys.path.insert(0,str(ROOT/"history_tree"))
    from history_tree import HistoryTreePolicy
    arm="tree_counts" if name=="history_tree" else "tree_context"
    return HistoryTreePolicy(ROOT,ROOT/"history_tree/results",arm=arm)


def run(name,dest,cases):
    policy=open_model(name)
    guide=ContextGuide(policy)
    oracle=CrossOracle()
    prior=FixedFramePrior.load()
    try:
        tmp=dest.with_suffix(".partial") if dest else None
        f=tmp.open("w") if tmp else None
        try:
            for row in cases:
                moves=row["scramble_moves"]
                if np.array_equal(apply(GOAL,moves),GOAL):
                    record={"verified":True,"instructions":[],"moves":[],"timing_s":0.}
                else:
                    result,duration=generate(moves,oracle,guide,prior)
                    record={**result,"timing_s":duration}
                record.update(id=row["id"],method=name,scramble_moves=moves)
                if f:
                    f.write(json.dumps(record,separators=(",",":"))+"\n")
                else:
                    print(json.dumps(record,indent=2))
        finally:
            if f:
                f.close()
        if tmp:
            tmp.replace(dest)
    finally:
        oracle.close()
        policy.close()


def compare(out):
    manifest=jsonlines(ROOT/"data/wca_benchmark.jsonl")
    judge=load(ROOT/"assessment/results/style_judge.pt")
    measures={}
    cache={}
    for name in (*NAMES,"existing","frequency"):
        if name in ("existing","frequency"):
            base="physical" if name=="existing" else "ngram"
            path=ROOT/"temporal_planner/guided"/(base+".jsonl")
        else:
            path=out/(name+".jsonl")
        plans=jsonlines(path)
        assert [(p["id"],p["scramble_moves"]) for p in plans]==[(s["id"],s["scramble_moves"]) for s in manifest]
        rows=measures[name]=[]
        for p in plans:
            verify(p["scramble_moves"],p)
            key=p["id"],tuple(p["moves"])
            if key not in cache:
                cache[key]=score(judge,p["scramble_moves"],canonical(p["moves"]))
            rows.append(dict(arm=name,id=p["id"],style=cache[key],length=len(p["moves"]),steps=len(p["instructions"])))
    draws=np.random.default_rng(40962).integers(0,len(manifest),(5000,len(manifest)))
    stats={}
    def comparisons(reference,arm):
        result={}
        for field in ("length","style"):
            diff=np.asarray([one[field]-two[field] for one,two in zip(measures[reference],measures[arm])])
            result[field]=[float(diff.mean()),*np.quantile(diff[draws].mean(1),[.025,.975]).tolist()]
        return result
    paired={}
    for name,rows in measures.items():
        stats[name]=dict(solved=len(rows),mean_style=np.mean([r["style"] for r in rows]),
                         mean_turns=np.mean([r["length"] for r in rows]),max_steps=max(r["steps"] for r in rows))
        if name!="track":
            paired[name]=comparisons("track",name)
    with (out/"guided_scores.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=measures["track"][0])
        writer.writeheader()
        for rows in measures.values():
            writer.writerows(rows)
    memory_pairs={arm:comparisons("memory",arm) for arm in ("existing","pca_memory","history_tree","hybrid_tree","frequency")}
    (out/"guided_summary.json").write_text(json.dumps({"models":stats,"track_minus":paired,
                                                       "memory_minus":memory_pairs},indent=2)+"\n")


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("model",choices=(*NAMES,"compare"))
    a.add_argument("--out",type=Path,default=HERE/"results")
    a.add_argument("--scramble",help="Supply a face-turn scramble to print one full solution.")
    args=a.parse_args()
    torch.set_num_threads(1)
    if args.model=="compare":
        compare(args.out)
    elif args.scramble is not None:
        run(args.model,None,[dict(id="input",scramble_moves=list(parse(args.scramble)))])
    else:
        run(args.model,args.out/(args.model+".jsonl"),jsonlines(ROOT/"data/wca_benchmark.jsonl"))

