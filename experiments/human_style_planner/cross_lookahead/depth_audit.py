"""Measure paired two-turn ranking gains by exact distance with equal scramble or competition weight."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
MODELS=('typed_graph','tuned_pdb','flat_mlp','shared_mlp','typed_rewired')


def estimate(n,y,cluster_index,draws,seed):
    sizes=np.bincount(cluster_index)
    successes=np.stack([np.bincount(cluster_index,weights=v) for v in y.T],axis=1)
    c=len(sizes)
    rates=successes/sizes[:,None]
    diffs=successes[:,0,None]-successes[:,1:]
    avgdiff=rates[:,0,None]-rates[:,1:]
    rng=np.random.default_rng(seed)
    boots={'equal_scrambles':[],'equal_competitions':[]}
    for lo in range(0,draws,64):
        pos=rng.integers(c,size=(min(64,draws-lo),c))
        boots['equal_scrambles'].append(diffs[pos].sum(1)/sizes[pos].sum(1)[:,None])
        boots['equal_competitions'].append(avgdiff[pos].mean(1))
    out={}
    for label,means in [('equal_scrambles',y.mean(0)),('equal_competitions',rates.mean(0))]:
        ci=np.quantile(np.concatenate(boots[label]),[.025,.975],axis=0).T
        delta=means[0]-means[1:]
        out[label]=dict(accuracy=dict(zip(MODELS,means.tolist())),
                        graph_minus={name:dict(delta=float(v),ci95=band.tolist())
                                     for name,v,band in zip(MODELS[1:],delta,ci)})
    return dict(scrambles=n,competitions=c,largest_competition_scrambles=int(sizes.max()),**out)


def main(csv_path,out):
    with csv_path.open() as f:
        rows=list(csv.DictReader(f))
    assert len({r['id'] for r in rows})==len(rows)
    y=np.asarray([[int(r[k]) for k in MODELS] for r in rows])
    assert np.isin(y,[0,1]).all()
    comp=np.array([r['competition'] for r in rows])
    depth=np.array([int(r['distance']) for r in rows])
    masks={'all':np.full(len(rows),True),'depth_lte7':depth<=7,'depth_gte8':depth>=8}
    results={}
    for k,mask in masks.items():
        _,ix=np.unique(comp[mask],return_inverse=True)
        results[k]=estimate(int(mask.sum()),y[mask],ix,3000,94523)
    out.write_text(json.dumps(dict(bootstrap='3,000 paired resamples of whole competitions with replacement per stratum, seed 94523. Scramble-weighted estimates pool starts. Competition-weighted estimates average competition-specific success rates within each stratum.',
        depth_histogram={str(k):int((depth==k).sum()) for k in np.unique(depth)},strata=results),indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=HERE/'results/per_start.csv')
    p.add_argument('--output',type=Path,default=HERE/'results/depth_audit.json')
    a=p.parse_args()
    main(a.input,a.output)
