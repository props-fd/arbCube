"""Evaluate the move-typed graph only on unknown physical symmetry classes."""
from pathlib import Path
import argparse,sys,json
import numpy as np
from paired import stats

def main(a):
    sys.path.insert(0,str(a.drill))
    from prepare import transitions
    from symmetry import signatures
    transitions(a.drill.parent)
    train=set();ss={}
    for s in ('train','validation','test'):
        z=np.load(a.drill/'dataset'/(s+'.npz'))
        keys=signatures(z,a.drill.parent)
        if s!='test': train.update(keys)
        else:
            y=z['y']
            keep=np.array([one not in train for one in keys])
            _,iq=np.unique(np.array(keys,dtype='V54')[keep],return_inverse=True)
    predictions={}
    for p in [a.weights/'predictions.npz',a.baseline/'baseline_predictions.npz']:
        z=np.load(p)
        for k in ('typed','typed_rewired','shared','graph','boosted','classical'):
            if k in z:predictions[k]=z[k].reshape(-1,4,6)[keep]
    predictions['graph']=predictions['typed']
    s=stats(y[keep],predictions,iq)
    a.out.write_text(json.dumps(dict(boards=int(keep.sum()),classes=int(len(set(iq))),methods=s),indent=2))
    print({k:v['acc'] for k,v in s.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for s in ('drill','weights','baseline','out'):p.add_argument('--'+s,required=True,type=Path)
    main(p.parse_args())
