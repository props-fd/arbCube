"""Cluster paired uncertainty by the physical cube, preserving the four rule variants."""
import argparse
import json
from pathlib import Path
import numpy as np
def interval(delta,seed=937):
    rng=np.random.default_rng(seed); by=delta.reshape(-1,4).mean(1)
    values=np.concatenate([by[rng.integers(0,len(by),size=(100,len(by)))].mean(1) for _ in range(50)])
    return [float(100*by.mean()),*(100*np.quantile(values,[.025,.975])).tolist()]
def main(a):
    paths=sorted(a.inputs.glob('*.npz'))
    rows={x.stem:dict(np.load(x)) for x in paths}
    if not rows:raise ValueError('No rollout predictions found')
    base=next(iter(rows.values()))
    decisions={}
    for k,r in rows.items():
        assert all(np.array_equal(base[f],r[f]) for f in ('board','grammar','depth'))
        decisions[k]=dict(shortest=(r['length']==r['depth']).astype(int),solved=(r['length']>=0).astype(int),queries=r['decisions'])
    table={}
    for k,v in decisions.items():
        table[k]={'shortest':int(v['shortest'].sum()),'complete':int(v['solved'].sum()),'mean_queries':float(v['queries'].mean())}
    graph_keys=[k for k in rows if k.endswith('_graph') or k=='graph']
    result={'table':table,'paired_differences_pp':{k:{j:interval(decisions[k]['shortest']-d['shortest']) for j,d in decisions.items() if j!=k} for k in graph_keys}}
    (a.inputs/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('inputs',type=Path);main(p.parse_args())
