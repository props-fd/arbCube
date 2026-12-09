"""Use the four-macro policy at every node of the same legal face-turn search."""
import sys
from pathlib import Path
import numpy as np
def init(name,args):
    sys.path.insert(0,str(args.piece_dir))
    from live import Policy
    model=Policy(args.drill,args.piece_weights,args.piece_dir/'baseline')
    kind=name.replace('macro_','')
    def score(b,g,x):
        pred=model(kind,b,g)
        return x[:,:,0].max(-1),pred
    return score,[('prior',0.),('prior',.25),('prior',.75),('prior_gated',.75)]
