"""Load the bidirectional policy for the common full-solution experiment."""
import sys
import numpy as np
import torch
def init(kind,a):
    sys.path.insert(0,str(a.dual))
    from prepare_dual import Features
    from dual_model import DualRank
    get=Features(a.drill)
    ck=torch.load(a.dual_weights/(kind+'.pt'),weights_only=True)
    net=DualRank(ck['kind'],ck['width']);net.load_state_dict(ck['state']);net.eval()
    def score(b,g,x):
        with torch.inference_mode():return net(torch.from_numpy(get(b,g))).numpy()
    return score
