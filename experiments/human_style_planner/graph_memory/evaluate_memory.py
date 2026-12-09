"""Compare graph and classical nearest neighbors using the exact same set of past human moves."""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
from memory_policy import NeighborIndex


def tune(index, neighbors, y, base):
    best=None
    for k in (4,16,64):
        for temperature in (.015,.05,.15):
            p=index.probabilities(neighbors,k,temperature)
            at=p[np.arange(len(y)),y]
            at_base=base[np.arange(len(y)),y]
            for weight in np.linspace(0,1,51):
                nll=float(-np.log((1-weight)*at_base+weight*at).mean())
                if best is None or nll<best[0]:
                    best=(nll,dict(k=k,temperature=temperature,weight=float(weight),validation_nll=nll))
    return best[1]


def by_subset(logs,y,masks,owners):
    na=len(np.unique(owners))
    weights=np.random.default_rng(288).multinomial(na,np.full(na,1./na),size=8000)
    out={}
    for mask_name,mask in masks.items():
        obs=y[mask]
        actor=owners[mask]
        counts=weights@np.bincount(actor,minlength=na)
        ok=counts>0
        acc={};nll={};measure={}
        for arm,p in logs.items():
            pp=p[mask];acc[arm]=(pp.argmax(1)==obs).astype(np.float32)
            nll[arm]=-pp[np.arange(len(obs)),obs]
            measure[arm]=dict(top1=float(acc[arm].mean()),nll=float(nll[arm].mean()),
                top3=float((np.argpartition(pp,-3,axis=1)[:,-3:]==obs[:,None]).any(1).mean()))
        intervals={}
        comparisons=[("graph","original"),("graph","classical"),("graph_alone","classical_alone"),("graph","previous_best"),
                     ("graph","rewired"),("graph_alone","rewired_alone")]
        for a,b in comparisons:
            pair=intervals[a+"_minus_"+b]={}
            for metric,v in (("top1",acc),("nll",nll)):
                diff=v[a]-v[b]
                delta=np.bincount(actor,diff,minlength=na)
                lo,hi=np.quantile((weights[ok]@delta)/counts[ok],[.025,.975])
                pair[metric]=[float(diff.mean()),float(lo),float(hi)]
        out[mask_name]=dict(n=int(mask.sum()),n_athletes=int(len(set(actor))),metrics=measure,intervals=intervals)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--cache",type=Path)
    a=parser.parse_args()
    root=a.root.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if not torch.backends.mps.is_available() or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK")=="1":
        raise RuntimeError("This experiment requires the Apple GPU without automatic CPU fallback.")
    torch.set_num_threads(1)
    sys.path[:0]=[str(root/"temporal_policy"),str(root/"model"),str(root/"action_effect")]
    from run import histories
    from context_policy import ContextPolicy
    from afterstate import AfterstatePolicy
    from cubie_audit import rotation_keys
    with np.load(root/"data/human_states.npz") as ds:
        s,y,sid,split,st,origin=(ds[k] for k in ("state","move","solve_id","split","stage","action_origin"))
    h,pos=histories(y,sid)
    tr=np.flatnonzero(split==0);te=np.flatnonzero(split==2)
    val=np.random.default_rng(9781).choice(np.flatnonzero(split==1),16384,replace=False)
    ids=np.r_[val,te]
    if a.cache:
        with np.load(a.cache) as cache:
            np.testing.assert_array_equal(ids,cache["ids"])
            logbase=cache["original"]
            previous=cache["effects"]
    else:
        base=ContextPolicy(root,root/"temporal_policy/results","physical")
        logbase=base.predict(s[ids],h[ids]);base.close()
        eff=AfterstatePolicy(root,root/"temporal_policy",root/"temporal_policy/results",root/"action_effect/results","physical")
        previous=eff.predict(s[te],h[te]);eff.close()
    probs=np.exp(logbase)
    history_views={}
    all_settings={}
    logs={"original":logbase[len(val):],"previous_best":previous}
    for arm in ("graph","classical","rewired"):
        t=time.perf_counter()
        idx=NeighborIndex(root,arm,"mps",(s[tr],h[tr],y[tr]))
        started=time.perf_counter()
        settings={}
        settings=tune(idx,idx.neighbors(s[val],h[val]),y[val],probs[:len(val)])
        print(arm,"frozen validation choice",settings,"index seconds",started-t,flush=True)
        test_neighbors=idx.neighbors(s[te],h[te])
        p=idx.probabilities(test_neighbors,settings["k"],settings["temperature"])
        combined=(1-settings["weight"])*probs[len(val):]+settings["weight"]*p
        logs[arm]=np.log(combined.clip(1e-30))
        logs[arm+"_alone"]=np.log(p.clip(1e-30))
        all_settings[arm]=settings
        history_views[arm]=dict(index_seconds=started-t,search_selection_seconds=time.perf_counter()-started,
          train_rows=len(tr),key_width=160,buckets={k:len(v[1]) for k,v in idx.buckets.items()},
          device=str(next(iter(idx.buckets.values()))[0].device),
          cosine_method="Exact matrix multiplication and torch.topk over each previous-action bucket on MPS.")
        del idx
        torch.mps.empty_cache()
        print(arm,"test queries complete",flush=True)
    keys=rotation_keys(s[np.r_[tr,te]])
    seen=set(keys[:len(tr)])
    novel=np.fromiter((v not in seen for v in keys[len(tr):]),bool,len(te))
    direct=origin[te]==0
    clean=pos[te]>=10
    for k in range(1,11):
        clean &= origin[np.maximum(te-k,0)]<=1
    with gzip.open(root/"data/human_trajectories.jsonl.gz","rt") as fh:
        athletes={r["row_id"]:r["athlete"] for r in map(json.loads,fh)}
    _,actors=np.unique([athletes[i] for i in sid[te]],return_inverse=True)
    exact=set(map(bytes,s[tr]))
    observed=np.fromiter((bytes(v) in exact for v in s[te]),bool,len(te))
    if np.any(novel&observed):
        raise ValueError("Rotation-novel set contains literal training board.")
    masks={"all":np.ones(len(te),bool),"novel_direct":novel&direct,"novel_direct_clean_history":novel&direct&clean,
           "cross":st[te]==0,"pairs":(st[te]>=1)&(st[te]<=4),"last_layer":st[te]>=5,
           "exact_train_board":observed,"no_exact_train_board":~observed}
    evaluated=by_subset(logs,y[te],masks,actors)
    (out/"settings.json").write_text(json.dumps(all_settings,indent=2)+"\n")
    with (out/"decision_audit.npz").open("wb") as f:
        np.savez_compressed(f,rows=te,athlete=actors,direct_novel=novel&direct,
                            **{arm:v.argmax(1)==y[te] for arm,v in logs.items()})
    summary=dict(chip=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
        version=torch.__version__,training_actions=len(tr),test_athletes=len(np.unique(actors)),
        validation_actions=len(val),test_actions=len(te),searches=history_views,subsets=evaluated)
    (out/"metrics.json").write_text(json.dumps(summary,indent=2)+"\n")
    for k in ("all","novel_direct","novel_direct_clean_history"):
        print(k,{arm:round(v["top1"],6) for arm,v in evaluated[k]["metrics"].items()},flush=True)


if __name__=="__main__":
    main()

