"""Freeze a simple performance ensemble on disjoint validation boards and audit on both test panels."""
import argparse
import itertools
import json
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.optimize import minimize
def confidence(a,clusters=5000):
    v=np.asarray(a).reshape(-1,4).mean(1);rng=np.random.default_rng(92741)
    boot=np.concatenate([v[rng.integers(len(v),size=(100,len(v)))].mean(1) for _ in range(clusters//100)])
    return [float(np.mean(v)),*np.quantile(boot,[.025,.975]).tolist()]
def main(a):
    nm=[n for n in a.names if (a.scores/(n+'__validation.npy')).exists()]
    if len(nm)!=len(a.names):raise ValueError('Missing predictions')
    ds={p:np.load(a.data/(p+'.npz') if p in ('validation','test') else a.extra/(p+'.npz'))['y'].reshape(-1,6) for p in ['validation','hard_val','test','hard_panel','confirmation']}
    temp={};all_p={k:[] for k in ds};groups=['validation','hard_val']
    def cost(truth,pr):
        return -np.mean((truth*np.log(pr.clip(1e-9))).sum(-1)/truth.sum(-1))
    for name in nm:
        scores={p:np.load(a.scores/(name+'__'+p+'.npy')).astype('f8') for p in ds}
        choices=np.exp(np.linspace(-2.5,2.5,31))
        temp[name]=float(min(choices,key=lambda t:sum(cost(ds[k],softmax(scores[k]/t,axis=1)) for k in groups)))
        for k in ds:all_p[k].append(softmax(scores[k]/temp[name],axis=1))
    for k in all_p:all_p[k]=np.stack(all_p[k],axis=-1)
    loss=lambda w:sum(cost(ds[k],all_p[k]@w) for k in groups)/len(groups)
    N=len(nm);fit=minimize(loss,np.ones(N)/N,method='SLSQP',bounds=[(0,1)]*N,constraints=[{'type':'eq','fun':lambda w:w.sum()-1}],options={'maxiter':150,'ftol':1e-9})
    if not fit.success:raise RuntimeError(fit.message)
    record={'methods':nm,'weights':dict(zip(nm,fit.x.tolist())),'temperatures':temp,'selection':'Equal weight to original and depth-expanded validation mean cross entropy. Temperature calibrated on validation, then fit nonnegative mixture.','panels':{}}
    for k,y in ds.items():
        scores=all_p[k]@fit.x
        m=scores.argmax(1);ids=np.arange(len(m));hits=y[ids,m].astype(int)
        np.save(a.scores/(a.tag+'__'+k+'.npy'),np.log(scores.clip(1e-9)).astype('f4'))
        record['panels'][k]={'correct':int(hits.sum()),'accuracy':float(hits.mean()),'paired_against':{name:confidence(hits-y[ids,all_p[k][...,j].argmax(1)].astype(int)) for j,name in enumerate(nm)}}
    a.out.write_text(json.dumps(record,indent=2)+'\n')
    print(record['weights'],{k:v['accuracy'] for k,v in record['panels'].items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--scores',type=Path,required=True);p.add_argument('--data',type=Path,required=True);p.add_argument('--extra',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--tag',required=True);p.add_argument('--names',nargs='+',required=True);main(p.parse_args())
