"""Select a probability mixture on validation and audit its held-out action predictions."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch

from track_policy import LAGS, PieceTracks, TrackNetwork, TrackPolicy
from train_tracks import load_dataset, make_tracks

@torch.inference_mode()
def predict_arm(net, tracks, h, states, prior):
    outputs=[]
    for i in range(0,len(states),512):
        t = torch.as_tensor(tracks[i:i+512])
        v = torch.as_tensor(h[i:i+512,-LAGS:])
        centers = torch.as_tensor(states[i:i+512,4::9])
        logits, _ = net(t,v,centers,torch.as_tensor(prior[v[:,-2],v[:,-1]]))
        outputs.append(logits.softmax(1).numpy())
    return np.concatenate(outputs)


def mix(pred, base, alpha):
    return (1-alpha)*base + alpha*pred


def select_weight(y, pred, base):
    weights = np.linspace(0,1,51)
    nll=[-np.log(mix(pred[np.arange(len(y)),y],base[np.arange(len(y)),y],a)).mean() for a in weights]
    i=int(np.argmin(nll))
    return dict(weight=float(weights[i]),validation_nll=float(nll[i]),standalone_nll=float(nll[-1]))


def evaluate(masks, models, y, athletes):
    n_athletes=len(np.unique(athletes))
    rng=np.random.default_rng(288)
    weights=rng.multinomial(n_athletes,np.full(n_athletes,1/n_athletes),size=8000)
    out={}
    for name, mask in masks.items():
        yy=y[mask]
        who=athletes[mask]
        totals=weights@np.bincount(who,minlength=n_athletes)
        ok=totals>0
        m={}; statistics={}
        for arm,logits in models.items():
            lm=logits[mask]
            top1=(lm.argmax(1)==yy).astype(np.float32)
            nll=-lm[np.arange(len(yy)),yy]
            top3=(np.argpartition(lm,-3,axis=1)[:,-3:]==yy[:,None]).any(axis=1)
            statistics[arm]=(top1,nll)
            m[arm]=dict(top1=float(top1.mean()),top3=float(top3.mean()),nll=float(nll.mean()))
        comparisons={}
        pairs=[("physical","original"),("physical","rewired"),("physical","trees"),("physical","action_effect"),
               ("physical_alone","rewired_alone"),("physical_alone","trees")]
        for a,b in pairs:
            paired={}
            for j,metric in enumerate(("top1","nll")):
                delta=statistics[a][j]-statistics[b][j]
                agg=np.bincount(who,weights=delta,minlength=n_athletes)
                bounds=np.quantile((weights[ok]@agg)/totals[ok],[.025,.975])
                paired[metric] = [float(delta.mean()),*bounds.tolist()]
            comparisons[a+"_minus_"+b]=paired
        out[name]=dict(n=int(mask.sum()),athletes=int(len(np.unique(who))),metrics=m,paired=comparisons)
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",required=True,type=Path)
    p.add_argument("--output",required=True,type=Path)
    p.add_argument("--cache",type=Path,help="Optional local directory for frozen predictions")
    p.add_argument("--prepare",action="store_true",help="Prepare cache for the independent frozen models")
    a=p.parse_args();root=a.root.resolve();output=a.output.resolve()
    torch.set_num_threads(1)
    s,y,st,sid,split,h,pos=load_dataset(root)
    geo=PieceTracks(root)
    prior=np.load(root/"model/checkpoints/boosted_prior.npy")
    train=np.flatnonzero(split==0)
    val=np.random.default_rng(9781).choice(np.flatnonzero(split==1),16384,replace=False)
    te=np.flatnonzero(split==2)
    ids=np.r_[val,te]
    path=(a.cache/"baselines.npz") if a.cache else None
    if path and path.is_file():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["ids"],ids)
            base,tree,effects=z["original"],z["trees"],z["effects"]
    else:
        sys.path.insert(0,str(root/"temporal_policy"))
        from context_policy import ContextPolicy
        sys.path.insert(0,str(root/"action_effect"))
        from afterstate import AfterstatePolicy
        pol=ContextPolicy(root,root/"temporal_policy/results","physical")
        base=pol.predict(s[ids],h[ids])
        pol.close()
        pol=ContextPolicy(root,root/"temporal_policy/results","tree_counts")
        tree=pol.predict(s[te],h[te]);pol.close()
        pol=AfterstatePolicy(root,root/"temporal_policy",root/"temporal_policy/results",root/"action_effect/results","physical")
        effects=pol.predict(s[te],h[te]);pol.close()
        if path:
            a.cache.mkdir(exist_ok=True,parents=True)
            np.savez(path,ids=ids,original=base,trees=tree,effects=effects)
    if a.prepare:
        return
    tracks,_=make_tracks(geo,s,h,pos)
    models={"original":base[len(val):], "trees":tree,"action_effect":effects}
    base_prob=np.exp(base)
    settings={}
    for arm in ("physical","rewired"):
        net=TrackNetwork(geo.pairs,arm=="rewired")
        net.load_state_dict(torch.load(output/(arm+".pt"),weights_only=True,map_location="cpu"))
        net.eval()
        arm_proba=predict_arm(net,tracks[ids],h[ids],s[ids],prior)
        settings[arm]=select_weight(y[val],arm_proba[:len(val)],base_prob[:len(val)])
        alpha=settings[arm]["weight"]
        combined=mix(arm_proba[len(val):],base_prob[len(val):],alpha)
        models[arm]=np.log(np.maximum(combined,1e-30))
        models[arm+"_alone"]=np.log(np.maximum(arm_proba[len(val):],1e-30))
    (output/"settings.json").write_text(json.dumps(settings,indent=2)+"\n")
    for arm in ("physical","rewired"):
        policy=TrackPolicy(root,output,arm)
        ii=np.arange(0,len(te),300)
        pred=policy.predict(s[te[ii]],h[te[ii]])
        np.testing.assert_allclose(models[arm][ii],pred,atol=4e-5)
        policy.close()
    from cubie_audit import rotation_keys
    keys=rotation_keys(s[np.r_[train,te]])
    seen=set(keys[:len(train)])
    novel=np.fromiter((key not in seen for key in keys[len(train):]),bool,len(te))
    with np.load(root/"data/human_states.npz") as ds:
        origins=ds["action_origin"]
    direct=origins[te]==0
    clean=pos[te]>=10
    for k in range(1,11):
        clean &= origins[np.maximum(te-k,0)]<=1
    with gzip.open(root/"data/human_trajectories.jsonl.gz","rt") as f:
        owners={v["row_id"]:v["athlete"] for v in map(json.loads,f)}
    _,ath=np.unique([owners[k] for k in sid[te]],return_inverse=True)
    masks={"all":np.ones(len(te),bool),"novel_direct":novel & direct,"novel_direct_clean_history":novel&direct&clean,
           "opening_stage":st[te]==0,"pair_stages":(st[te]>=1)&(st[te]<=4),"last_layer":st[te]>=5}
    stats=evaluate(masks,models,y[te],ath)
    if a.cache:
        np.savez_compressed(a.cache/"decision_audit.npz",rows=te,athlete=ath,direct_novel=novel&direct,
                            physical=models["physical"].argmax(1)==y[te],
                            rewired=models["rewired"].argmax(1)==y[te],
                            original=models["original"].argmax(1)==y[te])
    out=dict(validation_examples=len(val),test_solves=len(np.unique(sid[te])),test_athletes=len(np.unique(ath)),
             settings=settings,subsets=stats,
             interval="8,000 paired test-athlete resamples, conditional on the fitted networks.",
             deploy_probe_count=len(ii))
    (output/"metrics.json").write_text(json.dumps(out,indent=2)+"\n")
    for key in ("all","novel_direct","novel_direct_clean_history"):
        print(key, "accuracies", {k:round(v["top1"],5) for k,v in stats[key]["metrics"].items()},flush=True)


if __name__=="__main__":
    main()

