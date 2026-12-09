"""Explain where branch information corrects a competing ranker and publish paired counts."""
import argparse
from pathlib import Path
import json
import numpy as np

def analyze(source,chosen,metric,method,baseline):
    z=dict(np.load(source))
    rows=np.arange(z['y'].size//6);y=z['y'].reshape(-1,6)
    q=chosen[method].ravel();m=chosen[baseline].ravel()
    h=y[rows,q].astype(int);b=y[rows,m].astype(int)
    g=np.tile(np.arange(4),len(z['board']));d=np.repeat(z['d'][:,3],4)
    def stat(mask):
        if not mask.any():return {}
        return {'n':int(mask.sum()),'model':int(h[mask].sum()),'comparison':int(b[mask].sum()),'only_graph':int(((h>b)&mask).sum()),'only_comparison':int(((h<b)&mask).sum())}
    stats={'by_rule':{str(gr):stat(g==gr) for gr in range(4)},'by_unrestricted_depth':{str(k):stat(d==k) for k in sorted(set(d))},'by_tie':{'unique_shortest_first':stat(y.sum(1)==1),'multiple_optimal':stat(y.sum(1)>1)}}
    ix=np.flatnonzero(h>b)
    if len(ix):
        i=int(ix[0]);j=i//4;gr=i%4;inv=np.array([2,1,0,5,4,3]);names=np.array(['U','U2',"U'",'R','R2',"R'"])
        ref=z['routes'][j,gr,:z['d'][j,gr]]
        stats['illustrative_win']={'board':j,'grammar':gr,'scramble':' '.join(names[inv[z['routes'][j,3,:z['d'][j,3]][::-1]]]),'reference_solution':' '.join(names[ref]),'graph_first':names[q[i]],'comparison_first':names[m[i]],'all_optimal_first':names[y[i].astype(bool)].tolist(),'sample':'First matching row in fixed panel order'}
    return stats
def main(a):
    out={}
    for panel in ['test','hard_panel','confirmation']:
        p=a.choices/('choices_'+panel+'.npz');choices=np.load(p)
        data=(a.base if panel=='test' else a.extra)/(panel+'.npz')
        out[panel]={}
        for mod,base in [('typed_typed','typed_boost'),('wide_graph','wide_rule'),('wide_graph','wide_shared'),('depth_graph','depth_shared'),('mixed_graph','mixed_boost')]:
            if mod in choices and base in choices:out[panel][mod+' vs '+base]=analyze(data,choices,panel,mod,base)
    a.out.write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('choices','out','base','extra'):p.add_argument('--'+name,type=Path,required=True)
    main(p.parse_args())
