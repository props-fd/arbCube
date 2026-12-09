"""Replay depth-trained PyTorch networks and strong baselines on recorded and confirmation boards."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from threadpoolctl import threadpool_limits

def main(a):
    sys.path.insert(0,str(a.src))
    from depth_model import DepthNetwork
    from depth_control import score as hand_score
    from boost2 import features
    from joblib import load
    dnames={'validation':'near_validation','test':'near_test','hard_panel':'far_test','hard_val':'far_validation','confirmation':None}
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2)
    for kind in a.kinds:
        if kind in ['hand','boost']:
            rec=json.loads((a.controls/'selection.json').read_text());mdl=load(a.controls/'boost.joblib') if kind=='boost' else None
        else:
            ck=torch.load(a.weights/(kind+'.pt'),map_location='cpu',weights_only=True)
            net=DepthNetwork(ck['kind']);net.load_state_dict(ck['params']);net.eval()
        for panel,filename in dnames.items():
            z=np.load(a.data/(filename+'.npz') if filename else a.confirm);y=z['y'].reshape(-1,6);x=z['x']
            with torch.inference_mode(),threadpool_limits(2):
                if kind in ['hand','boost']:
                    f=x.astype('f4');valid=f[...,0]!=255;f[...,16:32]*=.25;f[~valid]=255
                    h=hand_score(f,rec['hand_grid']['w_beta_gamma'])*rec['hand_grid']['temperature']
                    scores=h
                    if kind=='boost':
                        feat,m=features(f);raw=np.zeros(m.shape);model_score=mdl.decision_function(feat[m])
                        if rec.get('logit_clip') is not None:model_score=np.clip(model_score,-rec['logit_clip'],rec['logit_clip'])
                        raw[m]=model_score;s=rec['selected']
                        scores=np.where(m,s['temperature']*raw+s['weight_h']*h,-1000)
                else:
                    scores=np.concatenate([net(torch.as_tensor(x[i:i+256]))[0].numpy() for i in range(0,len(x),256)])
            np.save(out/(a.prefix+'_'+kind+'__'+panel+'.npy'),scores.astype('f4'))
            print(a.prefix,kind,panel,y[np.arange(len(y)),scores.argmax(1)].mean(),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['src','weights','controls','data','out','confirm']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--prefix',required=True);p.add_argument('--kinds',nargs='+',default=['graph','shared','rewired','hand','boost']);main(p.parse_args())
