"""Calibrate two complementary typed-graph checkpoints on both validation ranges."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from paired import stats

def fit(scores,labels):
    # Equal mass to each validation panel, then equal mass to its rows.
    def objective(weight):
        loss=0.
        for z,y in zip(scores,labels):
            v=np.tensordot(weight,z,1)
            target=y/y.sum(-1,keepdims=True)
            loss+=.5*np.mean(logsumexp(v,axis=1)-(v*target).sum(-1))
        return loss
    return minimize(objective,np.ones(scores[0].shape[0])/scores[0].shape[0],method='L-BFGS-B',
        bounds=[(0.,3.)]*scores[0].shape[0]).x

def main(a):
    names={'validation':a.drill/'dataset/validation.npz','hard_val':a.parent/'hard_val.npz',
           'test':a.drill/'dataset/test.npz','hard_panel':a.parent/'hard_panel.npz','confirmation':a.parent/'confirmation.npz'}
    labels={k:np.load(v)['y'].reshape(-1,6) for k,v in names.items()}
    # Compare equal opportunity for validation calibration in every family.
    groups={'graph':['typed_typed','broad_typed'],'shared':['typed_shared','broad_shared'],'rewired':['typed_rewired','broad_rewired'],'boosted':['typed_boost','broad_boost']}
    weights={};scores={s:{} for s in names}
    for method,keys in groups.items():
        if not all((a.scores/(k+'__'+s+'.npy')).exists() for k in keys for s in names):
            continue
        data={s:np.array([np.load(a.scores/(k+'__'+s+'.npy')) for k in keys]) for s in names}
        w=fit([data['validation'],data['hard_val']],[labels['validation'],labels['hard_val']])
        weights[method]={'models':keys,'weights':w.tolist()}
        for s,z in data.items():scores[s][method]=np.tensordot(w,z,1)
    ans={'weights':weights,'panels':{s:stats(y,scores[s]) for s,y in labels.items()}}
    a.out.write_text(json.dumps(ans,indent=2))
    print({k:{m:round(r['acc'],4) for m,r in v.items()} for k,v in ans['panels'].items()})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('scores','drill','parent','out'):p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
