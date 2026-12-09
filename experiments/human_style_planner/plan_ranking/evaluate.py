"""Score human physical turns and complete plans in the reference frame of the scramble."""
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
from full_plans import (FixedFramePrior, CrossOracle, generate, jsonlines, verify, canonical,
                        load, score, BOARD, rollout)
from cube import GOAL, apply, parse, display
from fixed_graph import FixedGraph
from fixed_tree import FixedTree

ARMS=("graph","rewired","tree","frequency")


def open_policy(name,assets):
    if name=="frequency":
        return FixedFramePrior.load()
    if name=="tree":
        return FixedTree(assets)
    return FixedGraph(assets,name)


def paths(row):
    batches=[]
    for plan in row["candidates"]:
        moves=np.asarray(canonical(plan["moves"]),dtype=np.int64)
        if not len(moves):
            raise ValueError("Expected a nonsolved benchmark scramble")
        board=rollout(row["scramble_moves"],moves)
        if not np.array_equal(board[-1],BOARD.goal_color):
            raise ValueError("Invalid candidate")
        history=np.full((len(moves),2),27,dtype=np.uint8)
        for j in (1,2):
            history[j:,-j]=moves[:-j]
        batches.append((board[:-1],history,moves))
    return batches


def pick(arm,policy,row):
    seq=paths(row)
    if arm=="frequency":
        means=[policy.path(tuple(mv))/len(mv) for _,_,mv in seq]
    else:
        data,h,moves=(np.concatenate(v) for v in zip(*seq))
        p=policy.predict(data,h)
        nll=-p[np.arange(len(p)),moves]
        means=[v.mean() for v in np.split(nll,np.cumsum([len(mv) for _,_,mv in seq])[:-1])]
    costs=np.asarray(means)+.005*np.array([len(p["moves"]) for p in row["candidates"]])
    return int(np.argmin(costs))


def interval(diff,draws):
    return [float(diff.mean()),*np.quantile(diff[draws].mean(1),[.025,.975]).tolist()]


def evaluate_plans(output):
    cases=jsonlines(ROOT/"data/wca_benchmark.jsonl")
    pools=jsonlines(ROOT/"temporal_planner/results/candidates.jsonl")
    if [(c["id"],c["scramble_moves"]) for c in cases]!=[(c["id"],c["scramble_moves"]) for c in pools]:
        raise ValueError("Candidate set mismatch")
    if len({c["competition_id"] for c in cases})!=len(cases):
        raise ValueError("Repeated competition")
    judge=load(ROOT/"assessment/results/style_judge.pt")
    rows={}
    for arm in ARMS:
        policy=open_policy(arm,output)
        rows[arm]=[]
        try:
            with (output/(arm+"_plans.jsonl")).open("w") as f:
                for row in pools:
                    idx=pick(arm,policy,row)
                    plan=row["candidates"][idx]
                    verify(row["scramble_moves"],plan)
                    sty=score(judge,row["scramble_moves"],canonical(plan["moves"]))
                    rows[arm].append(dict(id=row["id"],arm=arm,choice=idx,style=sty,length=len(plan["moves"]),
                                         steps=len(plan["instructions"])))
                    f.write(json.dumps(dict(id=row["id"],scramble_moves=row["scramble_moves"],method=arm,**plan),
                                       separators=(",",":"))+"\n")
        finally:
            if hasattr(policy,"close"):
                policy.close()
    # Published earlier physical planner uses the same 12 candidates and held-grip/frequency combination.
    with (ROOT/"temporal_planner/results/per_start.csv").open() as f:
        prior={r["id"]:r for r in csv.DictReader(f) if r["arm"]=="physical"}
    rows["previous"]=[dict(id=c["id"],arm="previous",choice=int(prior[c["id"]]["pick"]),
                           style=float(prior[c["id"]]["style"]),length=int(prior[c["id"]]["htm"]),
                           steps=int(prior[c["id"]]["instructions"])) for c in cases]
    rng=np.random.default_rng(40962)
    draws=rng.integers(0,len(cases),(5000,len(cases)))
    estimates={}
    pairs={}
    for arm,data in rows.items():
        estimates[arm]={"starts":len(data),"mean_style":np.mean([r["style"] for r in data]),
                        "mean_length":np.mean([r["length"] for r in data]),"max_steps":max(r["steps"] for r in data)}
        if arm!="graph":
            pairs[arm]={field:interval(np.asarray([a[field]-b[field] for a,b in zip(rows["graph"],data)]),draws)
                        for field in ("style","length")}
    with (output/"plan_scores.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=rows["graph"][0])
        writer.writeheader()
        for data in rows.values():
            writer.writerows(data)
    (output/"plans.json").write_text(json.dumps({"models":estimates,"graph_minus":pairs},indent=2)+"\n")


def evaluate_actions(path,output):
    with np.load(path) as file:
        x,h,y,split,person,position=(file[k] for k in ("states","hist","moves","split","person","position"))
    ix=np.flatnonzero(split==2)
    y=y[ix]
    actors,ids=np.unique(person[ix],return_inverse=True)
    changes,stats={},{}
    prior=FixedFramePrior.load()
    for arm in ARMS:
        policy=open_policy(arm,output) if arm!="frequency" else prior
        try:
            if arm=="frequency":
                actions_prior=[18]*4
                probs=[]
                for i,code in zip(ix,y):
                    if position[i]==0:
                        actions_prior=[18]*4
                    probs.append(-prior.cost(tuple(actions_prior)))
                    actions_prior=[*actions_prior[1:],int(code)]
                logp=np.stack(probs)
            else:
                logp=np.concatenate([policy.predict(x[idx],h[idx]) for idx in np.array_split(ix,64)])
        finally:
            if hasattr(policy,"close"):
                policy.close()
        correct=logp.argmax(1)==y
        ll=-logp[np.arange(len(y)),y]
        stats[arm]={"count":len(y),"top1":float(correct.mean()),"nll":float(ll.mean())}
        changes[arm]=np.bincount(ids,weights=correct,minlength=len(actors))
    counts=np.bincount(ids,minlength=len(actors))
    draw=np.random.default_rng(8109).multinomial(len(actors),np.full(len(actors),1/len(actors)),size=8000)
    pairs={}
    for arm in ("tree","rewired","frequency"):
        diff=changes["graph"]-changes[arm]
        pairs[arm]=[float(diff.sum()/counts.sum()),*np.quantile((draw@diff)/(draw@counts),[.025,.975]).tolist()]
    summary={"test_people":len(actors),"rows_by_split":np.bincount(split).tolist(),"metrics":stats,"paired_top1":pairs}
    (output/"actions.json").write_text(json.dumps(summary,indent=2)+"\n")


def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("mode",choices=("actions","plans","solve"))
    a.add_argument("--assets",type=Path,default=HERE/"results")
    a.add_argument("--data",type=Path)
    a.add_argument("--model",choices=ARMS,default="graph")
    a.add_argument("--scramble")
    args=a.parse_args()
    torch.set_num_threads(1)
    if args.mode=="actions":
        evaluate_actions(args.data,args.assets)
    elif args.mode=="plans":
        evaluate_plans(args.assets)
    else:
        if args.scramble is None:
            a.error("The solve command requires --scramble")
        moves=list(parse(args.scramble))
        if np.array_equal(apply(GOAL,moves),GOAL):
            print(json.dumps({"verified":True,"moves":[],"instructions":[]}))
            return
        solver=CrossOracle()
        policy=open_policy(args.model,args.assets)
        try:
            row=next(generate([dict(id="input",scramble_moves=moves)],solver,FixedFramePrior.load()))
            plan=row["candidates"][pick(args.model,policy,row)]
            verify(moves,plan)
            print(json.dumps(plan,indent=2))
        finally:
            solver.close()
            if hasattr(policy,"close"):
                policy.close()


if __name__=="__main__":
    main()

