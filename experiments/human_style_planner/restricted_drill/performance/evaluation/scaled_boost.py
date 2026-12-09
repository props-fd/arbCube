"""Fit a learned classical control on all 293,544 decisions using the six-piece observations."""
import argparse,json
from pathlib import Path
import sys
import numpy as np
from scipy.special import logsumexp
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
def main(a):
    sys.path.insert(0,str(a.mixed))
    from depth_control import score,ce
    from boost2 import features
    old=json.loads((a.control/'selection.json').read_text())
    cfg=old['hand_grid']
    def get(file,labels=True):
        z=np.load(file);x=z['x'].astype('f4');mask=x[...,0]!=255;x[...,16:32]*=.25;x[~mask]=255
        f,m=features(x)
        return f,m,z['y'].reshape(-1,6),score(x,cfg['w_beta_gamma'])*cfg['temperature']
    a.out.mkdir(parents=True,exist_ok=True)
    fts=[];targets=[]
    for fld in ['near_train','far_train']:
        f,m,y,_=get(a.data/(fld+'.npz'));fts.append(f[m]);targets.append(y[m]);del f,m,y
    f=np.concatenate(fts);y=np.concatenate(targets);del fts,targets
    val=[get(a.data/(s+'.npz')) for s in ['near_validation','far_validation']]
    results=[]
    def raw(t,ff,mm):
        r=np.zeros(mm.shape);r[mm]=t.decision_function(ff[mm]).clip(-15,15);return r
    for leaves in [31,95]:
        tree=HistGradientBoostingClassifier(max_iter=200,max_leaf_nodes=leaves,learning_rate=.1,early_stopping=False,l2_regularization=1.,random_state=9991)
        tree.fit(f,y)
        base=[raw(tree,ff,m) for ff,m,_,_ in val]
        for t in [.5,1,2]:
            for w in [0,.5,1.,2.]:
                loss=[ce(np.where(m,s*t+w*h,-1000),yy) for s,(_,m,yy,h) in zip(base,val)]
                results.append(dict(leaves=leaves,temperature=t,weight_h=w,selection=(loss[0]+2*loss[1])/3))
        if min(results,key=lambda r:r['selection'])['leaves']==leaves:joblib.dump(tree,a.out/'boost.joblib',compress=3)
        print(leaves,min(results,key=lambda r:r['selection']),flush=True)
    rec={'trained_on':len(y),'training_decisions':293544,'logit_clip':15,'hand_grid':cfg,'selected':min(results,key=lambda r:r['selection']),'boost_grid':results}
    (a.out/'selection.json').write_text(json.dumps(rec,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['mixed','data','out','control']:p.add_argument('--'+k,type=Path,required=True)
    with threadpool_limits(2):main(p.parse_args())
