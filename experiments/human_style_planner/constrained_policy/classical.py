"""Fit a classical distance ranker with dense exact supervision on all 18 moves per state."""
import argparse
import json
from pathlib import Path
import numpy as np
import joblib
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent


def geometry(x):
    first=x[:,:,0].astype(np.float32)
    child=x[:,:,1:].astype(np.float32)
    lb=child.max(-1)
    mean=child.mean(-1)
    weighted=lb+.24*mean
    order=np.argsort(weighted,axis=2,kind="stable")
    index=order[:,:,0]
    best=np.take_along_axis(child,index[:,:,None,None],axis=2)[:,:,0]
    f=[first.max(-1),first.mean(-1),first.std(-1),lb.min(-1),lb.mean(-1),
       np.sum(lb==lb.min(-1,keepdims=True),axis=-1)]
    for values in [lb,mean,weighted]:
        o=np.sort(values,axis=-1)
        f.extend(o[:,:,k] for k in (0,1,3,7,-1))
    for a in [first,best,child.min(2),child.mean(2)]:
        f.extend(a[:,:,k] for k in range(15))
    return np.stack(f,-1)


def rule(x,mean,mix):
    candidates=x.max(-1)+mean*x.mean(-1)
    return candidates[:,:,1:].min(-1)+mix*candidates[:,:,0]


def accuracy(score, y):
    return y[np.arange(len(y)),score.argmin(1)].mean()


def fit(args):
    out=args.out;out.mkdir(exist_ok=True,parents=True)
    train=np.load(args.cache/"train-x.npy",mmap_mode="r")
    dev=np.load(args.cache/"validation-x.npy",mmap_mode="r")
    v=np.load(args.cache/"validation.npz")
    raw=[(accuracy(rule(dev,w,m),v["y"]),w,m) for w in (0,.05,.15,.3,.6,1) for m in (0,.1,.3,.6,1)]
    accuracy_rule,w,m=max(raw,key=lambda row:row[0])
    stats={"rule":dict(validation=float(accuracy_rule),weight=w,mix=m)}
    tx=np.concatenate([geometry(z) for z in np.array_split(train,50)])
    vx=np.concatenate([geometry(z) for z in np.array_split(dev,4)])
    labels=np.load(args.cache/"train.npz")["q"]
    bound=tx[:,:,0]
    target=(labels-bound).ravel()
    trial={}
    for kind, grid in [("ridge",[1,100,1000]),("boosted",[(15,80),(31,120),(31,220)])]:
        best=None
        for config in grid:
            if kind=="ridge":
                model=Ridge(alpha=config,solver="cholesky")
            else:
                leaves,it=config
                model=HistGradientBoostingRegressor(max_iter=it,max_leaf_nodes=leaves,
                    learning_rate=.15,min_samples_leaf=50,l2_regularization=1,
                    early_stopping=False,random_state=317)
            model.fit(tx.reshape(-1,tx.shape[-1]),target)
            pred=model.predict(vx.reshape(-1,vx.shape[-1])).reshape(len(dev),18)+vx[:,:,0]
            ce=float(np.mean(logsumexp(-3*pred,1)+3*(pred*v["y"]).sum(1)/v["y"].sum(1)))
            trial[str(config)]={"ce":ce,"accuracy":float(accuracy(pred,v["y"]))}
            print(kind,config,trial[str(config)],flush=True)
            if best is None or ce<best[0]:
                best=(ce,config)
                joblib.dump(model,out/f"{kind}.joblib",compress=3)
        stats[kind]=dict(selected=best[1],trials=trial);trial={}
        (out/"classical.json").write_text(json.dumps(stats,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",required=True,type=Path)
    p.add_argument("--out",type=Path,default=HERE/"results")
    with threadpool_limits(2):
        fit(p.parse_args())
