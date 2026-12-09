"""Validation-tuned classical backups and gradient boosting on the same macro tree."""
import argparse
import json
from pathlib import Path
import time

import joblib
import numpy as np
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from train_macro import OFFSETS,SIZES

HERE=Path(__file__).resolve().parent

def cost_for(g):
    return [1+(((np.arange(n)[None,:]%3)==1)&(((g[:,None]>>((np.arange(n)//(n//2))^(depth%2)))&1)==0))
            for depth,n in enumerate(SIZES)]

def table(x,g,weight):
    mix=x.max(-1).astype('f4')+weight*x.min(-1)
    parts=np.split(mix,OFFSETS[1:],axis=1)
    lower=np.split(x.max(-1).astype('f4'),OFFSETS[1:],axis=1)
    cost=cost_for(g)
    v=parts[-1]
    for i in (2,1,0):
        child=(v+cost[i+1]).reshape(len(x),SIZES[i],3)
        v=np.where(lower[i]==0,0,np.maximum(parts[i],child.min(-1)))
    return v+cost[0],parts[0]

def convert(macro,g):
    q=macro.reshape(-1,2,3)
    ban=(g[:,None]&np.array([1,2]))==0
    half=q[:,:,1]
    return np.stack((np.where(ban,np.minimum(q[:,:,0],half),q[:,:,0]),
                     np.where(ban,1e4,half),
                     np.where(ban,np.minimum(q[:,:,2],half),q[:,:,2])),axis=2).reshape(-1,6)

def grouped(x,g):
    # The original per-action packed subtree is retained alongside summaries.
    p=np.split(x,OFFSETS[1:],axis=1)
    cost=cost_for(g)
    parts=[]
    for i,layer in enumerate(p):
        raw=layer.reshape(len(x),6,-1,2)
        subtree=raw.max(-1)
        parts.extend([raw.reshape(len(x),6,-1),subtree.min(-1)[:,:,None],subtree.mean(-1)[:,:,None],
                      subtree.std(-1)[:,:,None],(subtree==subtree.min(-1,keepdims=True)).sum(-1)[:,:,None]])
    for w in [0,.2,.5,1.]:
        a,b=table(x,g,w)
        parts.extend([a[:,:,None],b[:,:,None],convert(a,g)[:,:,None]])
    parts.extend([np.broadcast_to(np.eye(6,dtype=np.float32),(len(x),6,6)),
                  np.broadcast_to(np.eye(4,dtype=np.float32)[g,None,:],(len(x),6,4))])
    return np.concatenate(parts,axis=-1).astype('f4')

def tree_features(x,g):
    raw=grouped(x,g)
    # Quarter-turn candidates can also begin a legal half macro at cost two.
    # Include that subtree's summaries/raw features for those specific cases.
    other=raw[:,[1,1,1,4,4,4]]
    disabled=(g[:,None] & np.array([1,1,1,2,2,2]))==0
    return np.concatenate([raw,np.where(disabled[:,:,None],other,0)],axis=-1)

def metrics(logit,y):
    lp=logit-logsumexp(logit,axis=1,keepdims=True)
    return dict(accuracy=float(y[np.arange(len(y)),logit.argmax(1)].mean()),ce=float(-(lp*y).sum(axis=1).__truediv__(y.sum(axis=1)).mean()))

def classical(x,g,setting):
    a,b=table(x,g,setting[0])
    return -convert(a+setting[1]*b,g)*setting[2]

def boosted(model,x,g,temp):
    features=tree_features(x,g)
    prob=model.predict_proba(features.reshape(-1,features.shape[-1]))[:,1].reshape(-1,6)
    valid=cost_for(g)[0]==1
    return np.where(valid,np.log(np.maximum(prob,1e-8))*temp,-1e4)

def main(data,out,trees):
    out.mkdir(parents=True,exist_ok=True)
    loads={n:np.load(data/(n+'.npz')) for n in ('train','validation','test')}
    results={}
    pred={}
    va=loads['validation']
    te=loads['test']
    def g(z):
        return np.tile(np.arange(4),len(z['board']))
    vy=va['y']
    settings=[]
    vx,vg=va['x'],g(va)
    for w in [0,.1,.25,.5,1.]:
        a,b=table(vx,vg,w)
        for beta in [0,.05,.2,.5]:
            val=-convert(a+beta*b,vg)
            for temp in [.5,1.,2.,4.]:
                settings.append((metrics(val*temp,vy),[w,beta,temp]))
    chosen=min(settings,key=lambda r:r[0]['ce'])
    pred['classical']=classical(te['x'],g(te),chosen[1])
    results['classical']=dict(validation=chosen,grid=settings,test=metrics(pred['classical'],te['y']))
    (out/'baseline.json').write_text(json.dumps(results,indent=2))
    np.savez_compressed(out/'baseline_predictions.npz',**pred)
    print('classical',chosen,results['classical']['test'],flush=True)
    if not trees: return
    tr=loads['train']
    x=tr['x']
    gram=g(tr)
    yi=tr['y']
    valid=cost_for(gram)[0]==1
    # Set-level weighting gives equal total positive mass for positions with
    # a unique or multiple correct commands.
    xx=[]
    for st in range(0,len(x),2048):
        z=tree_features(x[st:st+2048],gram[st:st+2048])
        xx.append(z[valid[st:st+2048]])
    xx=np.concatenate(xx)
    yy=yi[valid]
    weights=np.where(yi==1,1/yi.sum(1)[:,None],1/(valid.sum(1)-yi.sum(1)).clip(1)[:,None])[valid]
    bestloss=np.inf
    candidates=[]
    for leaves in (15,39):
        model=HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=leaves,learning_rate=.12,
          min_samples_leaf=32,l2_regularization=1.,early_stopping=False,random_state=318)
        with threadpool_limits(limits=3):
            model.fit(xx,yy,sample_weight=weights)
            scores=boosted(model,vx,vg,1.)
        local=[(metrics(scores*t,vy),t) for t in (1.,1.5,2.,2.5,3.)]
        val,t=min(local,key=lambda d:d[0]['ce'])
        candidates.append(dict(leaves=leaves,validation=val,temp=t))
        print('boost candidate',candidates[-1],flush=True)
        if val['ce']<bestloss:
            bestloss=val['ce']; joblib.dump(model,out/'boosted.joblib'); choice=(leaves,t)
    model=joblib.load(out/'boosted.joblib')
    with threadpool_limits(limits=3):
        pred['boosted']=boosted(model,te['x'],g(te),choice[1])
    results['boosted']=dict(candidates=candidates,chosen=choice,test=metrics(pred['boosted'],te['y']))
    (out/'baseline.json').write_text(json.dumps(results,indent=2))
    np.savez_compressed(out/'baseline_predictions.npz',**pred)
    print(results['boosted'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=HERE/'data')
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--trees',action='store_true')
    a=p.parse_args()
    main(a.data,a.out,a.trees)
