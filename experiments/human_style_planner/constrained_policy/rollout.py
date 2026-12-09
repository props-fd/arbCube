"""Evaluate complete greedy extended crosses, and emit full scramble-to-solved turn sequences."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from data import ROOT, HERE, trees, build, from_moves, TRANS, GOAL_S, IDS
from network import Ranker
from classical import geometry, rule
from leaf import Backup, LeafModel, leaf_inputs
import leaf_controls
sys.path.insert(0,str(ROOT/"pattern_witness"))
from bank import open_bank, features as five_features
from learner import Ranker as Witness
from search_witness import complete
from cube import parse, display, GOAL, apply
from planner import Oracle, PolicyScore, search


def select(out):
    groups=defaultdict(list)
    for file in out.glob("*.json"):
        row=json.loads(file.read_text())
        if "validation" in row and isinstance(row["validation"],list):
            key=row["kind"]
            if key in ("tree","attention","overlap"): key="graph"
            groups[key].append((min(x["nll"] for x in row["validation"]),file.stem))
    return {k:min(v)[1] for k,v in groups.items()}


def torch_fn(model, device):
    model=model.eval().to(device)
    @torch.inference_mode()
    def score(x):
        return torch.cat([model(torch.as_tensor(t,device=device)) for t in np.array_split(x,(len(x)+191)//192)]).cpu().numpy()
    return score


def choices(out,kinds,device):
    picks=select(out)
    s=json.loads((out/"classical.json").read_text())
    functions={}
    for k in kinds:
        if k.startswith("leaf_"):
            leaf=LeafModel().to(device).eval()
            leaf.load_state_dict(torch.load(out/"leaf.pt",map_location=device,weights_only=True))
            def transform(x, leaf=leaf):
                return leaf_inputs(torch.as_tensor(x,device=device),leaf)
            if k=="leaf_rule":
                spec=json.loads((out/"leaf_classical.json").read_text())
                def leaf_rule(x,tr=transform,spec=spec):
                    return leaf_controls.backup(tr(x).cpu().numpy(),spec["temp"],spec["mix"])
                functions[k]=leaf_rule
            elif k=="leaf_boosted":
                booster=joblib.load(out/"leaf_boosted.joblib")
                def leaf_boost(x,tr=transform,m=booster):
                    ft,base=leaf_controls.features(tr(x).cpu().numpy())
                    return base+m.predict(ft.reshape(-1,ft.shape[-1])).reshape(len(x),18)
                functions[k]=leaf_boost
            else:
                ck=torch.load(out/(picks[k]+".pt"),map_location="cpu",weights_only=True)
                head=Backup(ck["kind"],ck["width"]).to(device).eval()
                head.load_state_dict(ck["state"])
                @torch.inference_mode()
                def leaf_graph(x,tr=transform,head=head):
                    return head(tr(x)).cpu().numpy()
                functions[k]=leaf_graph
        elif k=="rule":
            functions[k]=lambda x:rule(x,s["rule"]["weight"],s["rule"]["mix"])
        elif k in ("ridge","boosted"):
            model=joblib.load(out/f"{k}.joblib")
            def pred(x,m=model):
                feats=geometry(x)
                return feats[:,:,0]+m.predict(feats.reshape(-1,feats.shape[-1])).reshape(len(x),18)
            functions[k]=pred
        elif k=="five_rule":
            cfg=json.loads((ROOT/"pattern_witness/results/summary.json").read_text())["classical"]
            functions[k]=lambda x:rule(x,cfg["weight"],cfg["beta"])
        elif k=="five_linear":
            from classical_witness import geometry as five_geometry
            with np.load(ROOT/"pattern_witness/full_data_classical/results/weights.npz") as fit:
                w=fit["selected"].copy()
            functions[k]=lambda x,w=w: -(five_geometry(x)@w)
        elif k=="five_graph":
            old=ROOT/"pattern_witness/results"
            ck=torch.load(old/(json.loads((old/"summary.json").read_text())["selected"]["graph"]+".pt"),map_location="cpu",weights_only=True)
            m=Witness(ck["mode"],ck["width"]);m.load_state_dict(ck["state"])
            fn=torch_fn(m,device)
            functions[k]=lambda x,f=fn:-f(x)
        else:
            ck=torch.load(out/(picks[k]+".pt"),map_location="cpu",weights_only=True)
            m=Ranker(ck["kind"],ck["width"]);m.load_state_dict(ck["state"])
            functions[k]=torch_fn(m,device)
    return functions


def following(states):
    return TRANS[IDS,np.arange(18)[None,:,None],states[:,None,:]]


def run_greedy(engine,bank,kind,score,starts,max_turns):
    states=starts.copy()
    n=len(starts)
    trajectory=np.full((n,max_turns), -1, dtype=np.int16)
    done=np.all(states==GOAL_S,1)
    visited=np.zeros((n,max_turns+1,6),np.int32);visited[:,0]=states
    for t in range(max_turns):
        ix=np.flatnonzero(~done)
        if not len(ix): break
        for batch in np.array_split(ix,(len(ix)+191)//192):
            st=states[batch]
            x = five_features(bank,st) if kind.startswith("five_") else trees(engine,st)
            z = score(x).copy()
            # Every arm checks currently visible goals before asking its ranker to extrapolate close to solved.
            # All single-deletion/four-piece views vanish together exactly when all six target pieces are solved.
            solved_at = ~np.any(x, axis=-1)
            via_one = solved_at[:, :, 0]
            via_two = solved_at[:, :, 1:].any(2)
            z = np.where(via_one, -2e7, np.where(via_two, -1e7, z))
            children=following(st)
            # All rankers follow the same legal constraints, and never revisit a projected state.
            repeated=(children[:,:,None,:]==visited[batch,None,:t+1,:]).all(-1).any(-1)
            if t:
                repeated|=np.arange(18)[None,:]//3==trajectory[batch,t-1,None]//3
            z[repeated]=np.inf
            dead=np.all(repeated,1)
            done[batch[dead]]=True
            move=np.argmin(z,axis=1)
            live=batch[~dead]
            trajectory[live,t]=move[~dead]
            states[live]=children[np.flatnonzero(~dead), move[~dead]]
            visited[live,t+1]=states[live]
            done[live]=np.all(states[live]==GOAL_S,1)
    return trajectory,np.all(states==GOAL_S,1)


def paired(diff,groups):
    ids,inv=np.unique(groups,return_inverse=True)
    n=np.bincount(inv)
    totals=np.bincount(inv,weights=diff.astype(float))
    gen=np.random.default_rng(992)
    stats=[]
    for _ in range(40):
        r=gen.integers(len(ids),size=(100,len(ids)))
        stats.extend(totals[r].sum(1)/n[r].sum(1))
    return [float(diff.mean()), *np.quantile(stats,[.025,.975]).tolist()]


def full_plans(reports,pcs,cache):
    rows=[json.loads(line) for line in (ROOT/"data/wca_benchmark.jsonl").read_text().splitlines()]
    ids=np.load(cache/"official.npz")["ids"]
    assert list(ids)==[r["id"] for r in rows]
    oracle=Oracle();plans=[];memo={}
    try:
        for i,row in enumerate(rows):
            per={}
            for name,out in reports.items():
                prefix=tuple(int(a) for a in out["path"][i] if a>=0)
                solved=bool(out["reached"][i])
                key=(i,prefix if solved else None)
                if key not in memo:
                    if solved:
                        record=complete(row["scramble_moves"],prefix,oracle)
                    else:
                        fallback=search(tuple(row["scramble_moves"]),oracle,PolicyScore(),rule=True,beam=1,variants=1,fixed_cross="D")
                        record=dict(full_solution=display(fallback["moves"]),instructions=fallback["instructions"],
                                    turns=len(fallback["moves"]),verified=True)
                    assert np.array_equal(apply(GOAL,row["scramble_moves"]+list(parse(record["full_solution"]))),GOAL)
                    memo[key]=record
                per[name]=dict(used_fallback=not solved,greedy_moves=display(prefix),**memo[key])
            plans.append(dict(id=row["id"],scramble=row["scramble"],methods=per))
    finally:oracle.close()
    with (pcs/"full_plans.jsonl").open("w") as f:
        for r in plans:f.write(json.dumps(r,separators=(",",":"))+"\n")
    return {k:dict(solved=len(plans),fallback=sum(p["methods"][k]["used_fallback"] for p in plans),
                   average_turns=float(np.mean([p["methods"][k]["turns"] for p in plans]))) for k in reports}


def evaluate(a):
    funcs=choices(a.out,a.methods,a.device)
    engine,bank=build(),open_bank(a.bank)
    for split in a.split:
        data=np.load(a.cache/f"{split}.npz");starts=data["s"];d=data["d"]
        groups=data["groups"] if "groups" in data else np.arange(len(d))
        all_methods={};summary={}
        for k,f in funcs.items():
            path,end=run_greedy(engine,bank,k,f,starts,a.turns)
            turns=(path>=0).sum(1)
            optimal=end&(turns==d)
            first=data["y"][np.arange(len(d)),path[:,0]].astype(bool)
            all_methods[k]=dict(path=path,reached=end,optimal=optimal,first=first)
            summary[k]=dict(n=len(end),optimal=int(optimal.sum()),reached=int(end.sum()),first=int(first.sum()),
                hard_n=int((d>=9).sum()),hard_optimal=int(optimal[d>=9].sum()),
                mean_success_turns=float(turns[end].mean()))
            print(split,k,summary[k],flush=True)
        lead=a.primary or json.loads((a.out/"frozen_selection.json").read_text())["primary"]
        for k,vals in summary.items():
            vals["paired_optimal"]=paired(all_methods[lead]["optimal"].astype(int)-all_methods[k]["optimal"],groups)
            vals["paired_first"]=paired(all_methods[lead]["first"].astype(int)-all_methods[k]["first"],groups)
        report=dict(selected=select(a.out),methods=summary,limit=a.turns,primary=lead)
        if split=="official" and a.full:report["full"]=full_plans(all_methods,a.out,a.cache)
        (a.out/f"{split}_summary.json").write_text(json.dumps(report,indent=2)+"\n")
        np.savez_compressed(a.out/f"{split}_rollouts.npz",states=starts,depth=d,
            groups=groups,ids=data["ids"] if "ids" in data else np.arange(len(d)),
            **{k+"_"+m:v for k,b in all_methods.items() for m,v in b.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--bank",type=Path,required=True)
    p.add_argument("--out",type=Path,default=HERE/"results")
    p.add_argument("--split",nargs="+",default=["official","extra","fresh"])
    p.add_argument("--methods",nargs="+",default=["graph","leaf_graph","leaf_rule","leaf_boosted","leaf_flat","leaf_shared","leaf_sorted","leaf_rewired","flat","shared","sorted","rewired","boosted","ridge","rule","five_rule","five_linear","five_graph"])
    p.add_argument("--primary",help="Override the frozen validation choice for a diagnostic run")
    p.add_argument("--turns",type=int,default=16)
    p.add_argument("--device",default="cpu")
    p.add_argument("--full",action="store_true")
    torch.set_num_threads(2)
    with threadpool_limits(limits=2):evaluate(p.parse_args())
