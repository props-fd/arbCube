"""Give classical backups the same independently trained leaf probabilities as the graph."""
import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from data import HERE


def features(a):
    a=a.astype(np.float32)
    root=a[:,:,0]
    leaves=a[:,:,1:]
    v=leaves[:,:,:,5]
    lo=root[:,:,7]*2+5-root[:,:,6]
    base=np.where(root[:,:,7]==-2.5,0,lo+v.min(2)+1)
    sort=np.argsort(v,axis=2,kind="stable")
    top=np.take_along_axis(leaves,sort[:,:,:2,None],axis=2)
    return np.concatenate([root,leaves.mean(2),leaves.max(2),leaves.min(2),
                           top.reshape(*a.shape[:2],16),np.sort(v,axis=2)],-1),base


def backup(a, temp, mix):
    a=a.astype(np.float32)
    lo=a[:,:,0,7]*2+5-a[:,:,0,6]
    v=a[:,:,1:,5]
    soft=v.min(2) if temp==0 else -temp*(logsumexp(-v/temp,2)-np.log(v.shape[2]))
    return np.where(a[:,:,0,7]==-2.5,0,lo+1+soft)+mix*(lo+a[:,:,0,5])


def fit(args):
    v=np.load(args.cache/"validation-leaf.npy")
    y=np.load(args.cache/"validation.npz")["y"]
    trials=[]
    for temp in (0,.1,.25,.5,1.):
        for mix in (0,.1,.3,.6,1.):
            z=backup(v,temp,mix)
            trials.append((float(y[np.arange(len(y)),z.argmin(1)].mean()),temp,mix))
    _,t,m=max(trials,key=lambda u:u[0]); result=dict(temp=t,mix=m,grid=trials)
    train=np.load(args.cache/"train-leaf.npy",mmap_mode="r")
    vx,vb=features(v)
    arrays=[features(train[i:i+512]) for i in range(0,len(train),512)]
    tx=np.concatenate([v[0] for v in arrays]);tb=np.concatenate([v[1] for v in arrays])
    tar=(np.load(args.cache/"train.npz")["q"]-tb).ravel()
    best=1e9;stats=[]
    for leaves in (15,31):
        g=HistGradientBoostingRegressor(max_iter=140, learning_rate=.15,max_leaf_nodes=leaves,
            random_state=543,early_stopping=False,l2_regularization=2)
        g.fit(tx.reshape(-1,tx.shape[-1]),tar)
        z=g.predict(vx.reshape(-1,vx.shape[-1])).reshape(-1,18)+vb
        loss=float(np.mean(logsumexp(-3*z,1)+3*(z*y).sum(1)/y.sum(1)))
        stats.append(dict(leaves=leaves,nll=loss,hit=float(y[np.arange(len(y)),z.argmin(1)].mean())))
        if loss<best:
            best=loss;result["leaves"]=leaves
            joblib.dump(g,args.out/"leaf_boosted.joblib",compress=3)
        print(stats[-1],flush=True)
    result['boosted']=stats
    (args.out/"leaf_classical.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",type=Path,required=True)
    p.add_argument("--out",type=Path,default=HERE/"results")
    with threadpool_limits(2):fit(p.parse_args())
