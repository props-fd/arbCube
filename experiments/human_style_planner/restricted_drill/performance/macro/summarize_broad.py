"""Paired audits on old and new depth ranges for all mixed-depth models."""
from pathlib import Path
import argparse,json
import numpy as np
from paired import stats
from classical import metrics

def main(a):
    with np.load(a.weights/'predictions.npz') as p:
        raw={k:p[k] for k in ('typed','shared','typed_rewired') if k in p}
        raw['graph']=raw['typed']
        labels=p['y']
    lines={}
    for name,sl in [('original',slice(None,12600)),('hard',slice(12600,None))]:
        pred={k:v[sl] for k,v in raw.items()}
        y=labels[sl]
        if a.baseline:
            with np.load(a.baseline/'baseline_predictions.npz') as p:
                for k in ('classical','boosted'):
                    if k in p:pred[k]=p[k][sl]
        if a.value:
            q=np.load(a.value/'test.npy')
            pred['depth_boosted']=q[sl]
        s=stats(y,pred)
        for k,v in pred.items():s[k]['ce']=metrics(v,y)['ce']
        lines[name]=s
    a.out.write_text(json.dumps(lines,indent=2))
    for n,s in lines.items():
        print(n,{k:round(v['acc'],4) for k,v in s.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--weights',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--baseline',type=Path);p.add_argument('--value',type=Path)
    main(p.parse_args())
