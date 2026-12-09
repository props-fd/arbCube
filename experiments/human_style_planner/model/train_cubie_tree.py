"""Strong tabular control sharing physical piece features with the neural graph.

Uses the same human trigram and the same XGBoost recipe/validation cohort as
the published state-aware baseline; the only new inputs describe oriented
physical pieces and pair slots. Stage and remaining heads also see these inputs.
"""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import xgboost as xgb
from boosted_baseline import histories, prior
from cubie_features import features

ROOT=Path(__file__).resolve().parent

def main(requested):
    start=time.monotonic()
    ds=dict(np.load(ROOT.parent/'data/human_states.npz'))
    h=histories(ds)
    tr=np.flatnonzero(ds['split']==0);te=np.flatnonzero(ds['split']==2)
    va=np.random.default_rng(107).choice(np.flatnonzero(ds['split']==1),size=8192,replace=False)
    prior_table=prior(ds,h,tr)
    groups=[tr,va,te]
    dm=[xgb.DMatrix(features(ds['state'][ix],h[ix]),nthread=2) for ix in groups]
    settings=json.loads((ROOT/'boosted_baseline_long.json').read_text())['config']
    settings.update(nthread=2)
    result=dict(n_features=dm[0].num_col(),training=len(tr),validation=len(va),test=len(te),heads={})
    for field,objective,num,metric in [('move','multi:softprob',27,'mlogloss'),('stage','multi:softprob',7,'mlogloss'),('remaining','reg:squarederror',None,'mae')]:
        if requested and field not in requested:
            continue
        cfg=dict(settings,objective=objective,eval_metric=metric)
        if num is None:
            cfg.pop('num_class',None)
        else:
            cfg['num_class']=num
        for ix,d in zip(groups,dm):
            d.set_label(ds[field][ix])
            d.set_base_margin(prior_table[h[ix,0],h[ix,1]] if field=='move' else np.array([],dtype='float32'))
        booster=xgb.train(cfg,dm[0],num_boost_round=200,evals=[(dm[1],'validation')],
                          early_stopping_rounds=8,verbose_eval=50)
        booster=booster[:booster.best_iteration+1]
        booster.save_model(ROOT/'checkpoints'/('cubie_tree_'+field+'.ubj'))
        p=booster.predict(dm[2]); y=ds[field][te]
        met=dict(rounds=booster.num_boosted_rounds())
        if num:
            met.update(accuracy=float((p.argmax(1)==y).mean()),nll=float(-np.log(p[np.arange(len(y)),y]).mean()))
            if field=='move':
                met['top3']=float((np.argpartition(p,-3,axis=1)[:,-3:]==y[:,None]).any(1).mean())
        else:
            met.update(mae=float(np.abs(p-y).mean()))
        result['heads'][field]=met
        print(field,met,flush=True)
    result['runtime_seconds']=time.monotonic()-start
    name = 'cubie_tree' if not requested else 'cubie_tree_' + '_'.join(requested)
    (ROOT/(name+'.json')).write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--heads',nargs='+',choices=['move','stage','remaining'])
    main(parser.parse_args().heads)
