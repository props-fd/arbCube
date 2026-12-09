"""Evaluate frozen checkpoints without fitting anything on either panel."""
import argparse
from pathlib import Path
import json
import sys
import numpy as np
import torch
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent
PANELS=['validation','test','hard_val','hard_panel','confirmation']
def get_panels(drill,extra):
    return {nm:dict(np.load(drill/'dataset'/(nm+'.npz') if nm in ('validation','test') else extra/(nm+'.npz'))) for nm in PANELS}
def save(out,method,panel,scores,y):
    assert scores.shape==y.reshape(-1,6).shape
    assert np.isfinite(scores).all()
    np.save(out/(method+'__'+panel+'.npy'),np.asarray(scores,'f4'))
    print(method,panel,float(y.reshape(-1,6)[np.arange(len(scores)),scores.argmax(-1)].mean()),flush=True)
def main(a):
    a.out.mkdir(parents=True,exist_ok=True)
    labels=get_panels(a.drill,a.extra)
    torch.set_num_threads(2);sys.path.insert(0,str(a.source.resolve()))
    if a.mode=='mixed':
        from model import Policy,get_x
        from mixed import init
        lib,_=init(a.drill,size=2)
        import baseline, boost2,joblib
        classical=a.source/'classical'
        c=json.loads((classical/'classical.json').read_text())
        boost=joblib.load(classical/'boost2.joblib')
        w=json.loads((classical/'boost2.json').read_text())['best']['weight']
        def extract(s,b,g,x):return get_x(lib,b,g,x)
        def score(kind,feat,grp):
            if kind=='classical':return baseline.hand(feat,c['params'])
            if kind=='boost':
                f,m=boost2.features(feat);p=np.zeros(m.shape);p[m]=boost.decision_function(f[m])
                return np.where(m,p*w+baseline.hand(feat,(.65,1.5,0)),-1e4)
            return np.concatenate([model(torch.as_tensor(k)).detach().numpy() for k in np.array_split(feat,(len(feat)+255)//256)])
        def load(kind):
            if kind in ['classical','boost']:return None
            ck=torch.load(a.weights/(kind+'.pt'),weights_only=True,map_location='cpu');mdl=Policy(kind,ck['width']);mdl.load_state_dict(ck['state']);return mdl.eval()
    elif a.mode=='macro':
        from live import Policy
        p=Policy(a.drill,a.weights,a.source/'baseline',device='cpu')
        def extract(s,b,g,x):return p.extract(b,g)
        def load(kind):return None
        def score(kind,feat,grp):
            return np.concatenate([p.score('boosted' if kind=='boost' else kind,feat[k:k+256],grp[k:k+256]) for k in range(0,len(feat),256)])
    elif a.mode=='dual':
        import joblib
        from prepare_dual import Features
        from dual_model import DualRank
        from dual_controls import features,rank
        f=Features(a.drill);ctrl=json.loads((a.source/'controls/dual_controls.json').read_text());boost=joblib.load(a.source/'controls/dual_boost.joblib')
        def extract(s,b,g,x):return f(b,g)
        def load(kind):
            if kind in ['classical','boost']:return None
            ck=torch.load(a.weights/(kind+'.pt'),weights_only=True,map_location='cpu');m=DualRank(kind,ck['width']);m.load_state_dict(ck['state']);return m.eval()
        def score(kind,feat,grp):
            if kind in ['classical','boost']:
                ft,m,r=features(feat);base=rank(r,ctrl['cfg'])
                if kind=='classical':return base
                s=np.full(m.shape,-1e3);s[m]=boost.decision_function(ft[m]);return s*ctrl['boost']['scale']+base
            return np.concatenate([model(torch.as_tensor(k)).detach().numpy() for k in np.array_split(feat,(len(feat)+255)//256)])
    with torch.inference_mode(),threadpool_limits(2):
        for split,z in labels.items():
            g=np.tile(np.arange(4,dtype='u1'),len(z['board']));b=np.repeat(z['board'],4)
            feat=extract(split,b,g,z['x'].reshape(-1,6,7,2))
            for kind in a.kinds:
                model=load(kind);s=score(kind,feat,g)
                save(a.out,(a.prefix or a.mode)+'_'+kind,split,s,z['y'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['mixed','macro','dual'],required=True);p.add_argument('--source',type=Path,required=True);p.add_argument('--weights',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--extra',type=Path,required=True);p.add_argument('--drill',type=Path,required=True);p.add_argument('--prefix');p.add_argument('--kinds',nargs='+',default=['graph','shared','rewired','classical','boost']);main(p.parse_args())
