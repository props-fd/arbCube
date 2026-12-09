"""Tune a two-sided pattern-distance rule and boosted trees on identical node observations."""
import argparse
import json
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from scipy.special import logsumexp

def features(x):
    ok=x[...,0]!=255
    hi=x.max(-1).astype('f4')
    mean=x.mean(-1,dtype='f4')
    vec=[];rules=[]
    for w in (0,.15,.55,1.):
        h=hi+w*mean
        f=h[:,:,1:7].min(-1)+1
        back=h[:,:,7:].reshape(len(x),6,6,7)
        sub=back[:,:,:,1:].min(-1)+1
        end=np.maximum(back[:,:,:,0],np.where(back[:,:,:,0]==0,0,sub)).min(-1)+1
        root=h[:,:,0]
        for node in [root,f,end,np.maximum(f,end)]:
            vec.extend([node,node-node.min(1,keepdims=True)])
        rules.append((root,f,end))
    both=hi[:,:,7:].reshape(len(x),6,6,7)
    branches=both[:,:,:,1:].min(-1)
    flat=np.concatenate([np.stack(vec,-1), x[:,:,:7].reshape(len(x),6,-1),np.sort(branches,-1),np.sort(both[:,:,:,0],-1),np.sort(both[:,:,:,1:].reshape(len(x),6,-1),-1)],axis=-1).astype('f4')
    return flat,ok[:,:,0],rules

def rank(rules,settings):
    w,ff,bb,m=settings
    root,f,b=rules[w]
    return -np.maximum(root,np.maximum(f,b))-ff*f-bb*b-m*root

def hit(s,y):
    return float(y[np.arange(len(y)),s.argmax(-1)].mean())

def main(data,out):
    out.mkdir(exist_ok=True);feats={};yy={}
    for name in ['validation','train','test']:
        z=np.load(data/(name+'.npz'));feats[name]=features(z['x']);yy[name]=z['y'].reshape(-1,6)
    X,ok,r=feats['validation']
    scores=[]
    for w in range(4):
        for f in (0,.15,.4):
            for b in (0,.15,.4):
                for m in (0,.15,.4):
                    idx=(w,f,b,m);scores.append((hit(rank(r,idx),yy['validation']),idx))
    _,cfg=max(scores,key=lambda z:z[0])
    outp={};records={};save={}
    tm,tl,_=feats['train'];vbase=rank(r,cfg)
    for name in ['validation','test']:
        save['hand_'+name]=rank(feats[name][2],cfg)
    for l in [31,79]:
        tree=HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=l,random_state=6743,early_stopping=False)
        tree.fit(tm[tl],yy['train'][tl])
        z=np.full(ok.shape,-1e3);z[ok]=tree.decision_function(X[ok]);ts=[]
        for scale in [.2,.5,1.,2.,6.,20.]:ts.append((hit(z*scale+vbase,yy['validation']),scale))
        val,scale=max(ts,key=lambda z:z[0]);records[l]=[val,scale]
        print('tree',l,val,scale,flush=True)
        if not outp or val>outp['validation']:
            outp={'validation':val,'leaves':l,'scale':scale}
            joblib.dump(tree,out/'dual_boost.joblib',compress=3)
            for name in ['validation','test']:
                x,ok2,_=feats[name];s=np.full(ok2.shape,-1e3);s[ok2]=tree.decision_function(x[ok2])
                save['boost_'+name]=s*scale+save['hand_'+name]
    np.savez_compressed(out/'dual_controls.npz',**{k:v.astype('f4') for k,v in save.items()})
    print(outp,cfg,flush=True)
    rec={'cfg':cfg,'grid':records,'boost':outp,'test':{k:hit(save[k+'_test'],yy['test']) for k in ['hand','boost']}}
    (out/'dual_controls.json').write_text(json.dumps(rec,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('data'));p.add_argument('--out',type=Path,default=Path('controls'))
    a=p.parse_args()
    with threadpool_limits(2):main(a.data,a.out)
