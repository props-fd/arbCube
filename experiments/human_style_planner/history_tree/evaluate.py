"""Calibrate tree updates on validation participants; measure top-one on untouched test actions."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch
from history_tree import HistoryTreePolicy, normalize


def mean_nll(logits,y):
    return float(-normalize(logits)[np.arange(len(y)),y].mean(dtype="float64"))


def fit_scale(base,delta,y):
    # A single nonnegative validation-tuned temperature on the additional tree correction;
    # include zero to permit a return to the original model.
    grid=np.linspace(0.,2.,41)
    scores=[mean_nll(base+weight*delta,y) for weight in grid]
    pick=np.argmin(scores)
    return {"scale":float(grid[pick]),"validation_nll":scores[pick],"base_validation_nll":scores[0]}


def metrics(logp,y,mask):
    p=logp[mask]; a=y[mask]
    return {"top1":float((p.argmax(1)==a).mean()),"nll":mean_nll(p,a),
            "top3":float((np.argpartition(p,-3,axis=1)[:,-3:]==a[:,None]).any(1).mean())}


def main(root,out,export):
    sys.path.insert(0,str(root/"temporal_policy"))
    sys.path.insert(0,str(root/"model"))
    from context_policy import ContextPolicy
    from run import histories
    from cubie_audit import rotation_keys
    torch.set_num_threads(1)
    with np.load(root/"data/human_states.npz") as d:
        s,y,sid,split,origin,stage=(d[k] for k in ("state","move","solve_id","split","action_origin","stage"))
    h,_=histories(y,sid)
    with np.load(out/"temporary_predictions.npz") as raw:
        pred={k:raw[k] for k in raw}
    val,te=pred["valid_rows"],pred["test_rows"]
    assert np.all(split[val]==1) and np.array_equal(te,np.flatnonzero(split==2))
    settings={}; results={}
    for arm in ("tree","tree_counts","tree_context"):
        print("calibrating",arm,flush=True)
        parent=None if arm=="tree" else ContextPolicy(root,root/"temporal_policy/results",arm=arm)
        try:
            for name,ix in (("valid",val),("test",te)):
                base=pred[name+"_base"]
                delta=pred[name+"_extended"]-base
                old=normalize(base) if parent is None else parent.predict(s[ix],h[ix])
                if name=="valid":
                    settings[arm]=fit_scale(old,delta,y[ix])
                else:
                    results["previous_"+arm]=old
                    results[arm]=normalize(old+settings[arm]["scale"]*delta)
        finally:
            if parent is not None:
                parent.close()
    (out/"calibration.json").write_text(json.dumps(settings,indent=2)+"\n")
    probe=np.random.default_rng(123540).choice(len(te),151,replace=False)
    for arm in settings:
        model=HistoryTreePolicy(root,out,arm)
        try:
            np.testing.assert_allclose(model.predict(s[te[probe]],h[te[probe]]),results[arm][probe],atol=1e-4)
        finally:
            model.close()
    fixed=ContextPolicy(root,root/"temporal_policy/results",arm="physical")
    try:
        results["previous_graph"]=fixed.predict(s[te],h[te])
    finally:
        fixed.close()
    train=np.flatnonzero(split==0)
    keys=rotation_keys(s[np.r_[train,te]]);seen=set(keys[:len(train)])
    novel=np.fromiter((r not in seen for r in keys[len(train):]),bool,len(te))
    with gzip.open(root/"data/human_trajectories.jsonl.gz","rt") as f:
        actors={r["row_id"]:r["athlete"] for r in map(json.loads,f)}
    names,idx=np.unique([actors[k] for k in sid[te]],return_inverse=True)
    weights=np.random.default_rng(288).multinomial(len(names),np.full(len(names),1/len(names)),size=8000)
    masks={"all":np.ones(len(te),bool),"rotation_novel_direct":novel & (origin[te]==0),
           "direct_face":origin[te]==0,"pairs":(stage[te]>=1)&(stage[te]<=4),
           "cross":stage[te]==0,"last_layer":stage[te]>=5}
    rec={}
    for name,mask in masks.items():
        unit=idx[mask];counts=np.bincount(unit,minlength=len(names));denom=weights@counts
        metrics_table={k:metrics(v,y[te],mask) for k,v in results.items()}
        comparisons={}
        primary=results["tree_context"][mask].argmax(1)==y[te][mask]
        for k,v in results.items():
            delta=primary.astype(float)-(v[mask].argmax(1)==y[te][mask])
            boot=weights@np.bincount(unit,weights=delta,minlength=len(names))
            ok=denom>0
            comparisons[k]=[float(delta.mean()),*map(float,np.quantile(boot[ok]/denom[ok],[.025,.975]))]
        rec[name]={"rows":int(mask.sum()),"actors":int((counts>0).sum()),"metrics":metrics_table,
                   "learned_history_tree_minus_other":comparisons}
    report={"calibration":settings,"subsets":rec,"test_solves":int(len(set(sid[te]))),
            "validation_participants":len({actors[i] for i in sid[val]}),"matched_deployment_probes":len(probe)}
    (out/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    if export:
        np.savez_compressed(export,rows=te,athlete=idx.astype("uint8"),direct_novel=masks["rotation_novel_direct"],
                     **{k:(v.argmax(1)==y[te]) for k,v in results.items()})
    print("Full test",rec["all"]["metrics"],flush=True)
    print("Direct unseen",rec["rotation_novel_direct"]["metrics"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--export-decision-audit",type=Path)
    args=p.parse_args()
    main(args.root.resolve(),args.output.resolve(),args.export_decision_audit)

