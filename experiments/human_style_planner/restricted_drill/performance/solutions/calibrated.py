"""Fit when to use a learned ranking or its classical prior using validation-only labels."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.special import expit
from threadpoolctl import threadpool_limits
import joblib
from runtime import inference_bank as bank_for
from planner import get_obs

def features(hand,pol,gram,raw):
    m=raw[:,:,0,0]!=255
    hh=np.where(m,hand,-1e3);pp=np.where(m,pol,-1e3)
    hp=np.where(m,hh-hh.max(1,keepdims=True),-50)
    sp=np.where(m,pp-pp.max(1,keepdims=True),-50)
    hc=hp.argmax(1);sc=sp.argmax(1);rows=np.arange(len(hh))
    hs=np.sort(-hp,axis=1).clip(0,20);ss=np.sort(-sp,axis=1).clip(0,20)
    return np.column_stack((ss[:,1:4],hs[:,1:4],sp[rows,hc],hp[rows,sc],
        hh.max(1),pp.max(1),gram,hc,sc,
        raw[:,:,0].max(-1).min(1),raw[:,:,0].min(-1).min(1)))
def compute(b,gg,x,model,hand):
    return hand(b,gg,x),model(b,gg,x)
def read(split,model,hand,bank,limit):
    with np.load(split) as f:
        b=np.repeat(f['board'][:limit],4);gg=np.tile(np.arange(4,dtype=np.uint8),len(b)//4)
        yy=f['y'][:limit].reshape(-1,6); x=f['x'][:limit].reshape(-1,6,7,2) if 'x' in f and f['x'].shape[-2:]==(7,2) else None
    zz=[];rr=[];ww=[]
    for off in range(0,len(b),256):
        bb=b[off:off+256];g=gg[off:off+256]
        src=get_obs(bank,bb,g)[0] if x is None else x[off:off+256]
        h,p=compute(bb,g,src,model,hand);f=features(h,p,g,src)
        y=yy[off:off+len(g)];k=np.arange(len(g))
        dh=y[k,p.argmax(1)].astype(int)-y[k,h.argmax(1)].astype(int)
        select=dh!=0
        zz.append(f[select]);rr.append((dh[select]>0).astype(int));ww.append(np.full(select.sum(),1/len(b)*10000))
    return np.concatenate(zz),np.concatenate(rr),np.concatenate(ww)
def lock(sym_dir,kind):
    from symmetry_policy import init_policy
    return init_policy(sym_dir/(kind+'.pt')),init_policy(classical=True)
def train(a):
    sys.path.insert(0,str(a.pattern));sys.path.insert(0,str(a.drill))
    a.out.mkdir(exist_ok=True); bank,_=bank_for(a.drill)
    for kind in a.models:
        model,hand=lock(a.sym_weights,kind)
        parts=[read(p,model,hand,bank,a.n) for p in [a.drill/'dataset'/'validation.npz',a.hard]]
        x,y,w=[np.concatenate(z) for z in zip(*parts)]
        # Low-complexity weighted binomial selector. Only disagreed decisions on
        # which exactly one candidate is correct can change the policy.
        estimator=HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=7,min_samples_leaf=18,
            l2_regularization=2.0,learning_rate=.08,early_stopping=False,random_state=531)
        estimator.fit(x,y,sample_weight=w)
        joblib.dump(estimator,a.out/(kind+'.joblib'),compress=3)
        stats=dict(examples=len(x),sources=[len(t[0]) for t in parts],labels=np.bincount(y).tolist(),equal_domain_weight=True)
        (a.out/(kind+'.json')).write_text(json.dumps(stats,indent=2)+'\n');print(kind,stats,flush=True)
def init(kind,a):
    sys.path.insert(0,str(a.pattern));model,hand=lock(a.sym_weights,kind)
    estimator=joblib.load(a.selector/(kind+'.joblib'))
    def score(b,g,x):
        h,p=compute(b,g,x,model,hand);f=features(h,p,g,x)
        w=estimator.predict_proba(f)[:,1]>.5
        return np.where(w[:,None],p,h)
    return score
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--drill',type=Path,required=True);p.add_argument('--hard',type=Path,required=True)
    p.add_argument('--sym-weights',type=Path,required=True);p.add_argument('--pattern',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--models',nargs='+',default=['graph','shared','rewired']);p.add_argument('--n',type=int,default=1600)
    torch.set_num_threads(2)
    with threadpool_limits(2):train(p.parse_args())
