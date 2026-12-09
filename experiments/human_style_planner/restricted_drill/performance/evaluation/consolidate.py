"""Read the frozen score files and compute board-cluster comparisons, query accuracy and paired uncertainty."""
import argparse
from pathlib import Path
import itertools
import json
import numpy as np

def main(a):
    panels=['validation','hard_val','test','hard_panel','confirmation']
    ys={s:np.load((a.data if s in ('validation','test') else a.extra)/(s+'.npz'))['y'].reshape(-1,6) for s in panels}
    preds={};acc={};counts={}
    for s,y in ys.items():
        board=np.load((a.data if s in ('validation','test') else a.extra)/(s+'.npz'))['board']
        names=[f.name[:-(len(s)+6)] for f in sorted(a.scores.glob('*__'+s+'.npy'))]
        hist={};acc[s]={};counts[s]={}
        choices={}
        for n in names:
            q=np.load(a.scores/(n+'__'+s+'.npy'));assert q.shape==y.shape and np.isfinite(q).all(),(s,n,q.shape)
            chosen=q.argmax(1);h=y[np.arange(len(y)),chosen].astype('i2');hist[n]=h.reshape(-1,4)
            acc[s][n]=float(h.mean());counts[s][n]=int(h.sum());choices[n]=chosen.reshape(-1,4).astype('u1')
        np.savez_compressed(a.out/('choices_'+s+'.npz'),board=board,labels=y.reshape(-1,4,6),**choices)
        preds[s]=hist
    pairs={}
    for s in ['test','hard_panel','confirmation']:
        # Same set of board bootstrap samples for all methods on a given panel.
        names=sorted(preds[s]);m=np.stack([preds[s][n].mean(1) for n in names],axis=1);N=len(m)
        rng=np.random.default_rng(66191)
        sampled=np.concatenate([m[rng.integers(N,size=(50,N))].mean(1) for _ in range(100)])
        pairs[s]={}
        for i,j in itertools.combinations(range(len(names)),2):
            delta=sampled[:,i]-sampled[:,j]
            d=100*(m[:,i].mean()-m[:,j].mean())
            lo,hi=100*np.quantile(delta,[.025,.975])
            pairs[s][names[i]+' minus '+names[j]]=[d,lo,hi]
    (a.out/'first_moves.json').write_text(json.dumps({'accuracy':acc,'correct':counts,'paired_pp':pairs},indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['data','extra','scores','out']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True);main(a)
