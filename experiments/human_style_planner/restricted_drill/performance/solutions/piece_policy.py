"""Expose the cross-piece pattern distance and rankers to the full-route evaluator."""
import json
import sys
from pathlib import Path
import joblib
import numpy as np
def init(name,args):
    sys.path.insert(0,str(args.piece_dir))
    from mixed import init as start
    from model import get_x,init_policy
    from baseline import hand
    lib,sizes=start(size=2)
    settings=json.loads((args.piece_dir/'classical'/'classical.json').read_text())['params']
    kind=name.removeprefix('pattern_')
    if kind=='boosted':
        from boost2 import features
        model=joblib.load(args.piece_dir/'classical'/'boost2.joblib')
        alpha=json.loads((args.piece_dir/'classical'/'boost2.json').read_text())['best']['weight']
    elif kind!='classical':
        p=init_policy(args.piece_weights/(kind+'.pt'))
    def score(b,g,x):
        raw=get_x(lib,b,g,x); h=-hand(raw,settings)
        if kind=='classical':q=-h
        elif kind=='boosted':
            feats,mask=features(raw)
            q=np.full(mask.shape,-1.e4)
            q[mask]=alpha*model.decision_function(feats[mask])-h[mask]
        else:q=p(b,g,x)
        return h,q
    return score,[('value',0.),('value',.25),('value',.75),('value',2.),('value',4.),('value_gated',.25),('prior',.75),('policy',1.)]
