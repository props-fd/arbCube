"""Estimate CFOP stage and remaining actions using classical state features from boosted_baseline.py."""
import json,time
from pathlib import Path
import numpy as np
import xgboost as xgb
from boosted_baseline import BASE,features,histories,prior
def main():
    start=time.monotonic();ds=dict(np.load(BASE.parent/'data'/'human_states.npz'))
    folds=ds['split'];h=histories(ds);tr=np.flatnonzero(folds==0);va=np.random.default_rng(107).choice(np.flatnonzero(folds==1),8192,replace=False);te=np.flatnonzero(folds==2)
    np.save(BASE/'checkpoints'/'boosted_prior.npy',prior(ds,h,tr).astype(np.float32))
    matrices=[xgb.DMatrix(features(ds['state'][ix],h[ix]),nthread=2) for ix in (tr,va,te)]
    params={'max_depth':5,'eta':.15,'tree_method':'hist','max_bin':32,'subsample':.85,'colsample_bytree':.8,'nthread':2,'seed':224}
    result={}
    for target,objective,metric in [('stage','multi:softprob','mlogloss'),('remaining','reg:squarederror','mae')]:
        for x,ix in zip(matrices,(tr,va,te)):x.set_label(ds[target][ix])
        settings=params|{'objective':objective,'eval_metric':metric}
        if target=='stage':settings['num_class']=7
        booster=xgb.train(settings,matrices[0],num_boost_round=200,evals=[(matrices[1],'val')],early_stopping_rounds=8,verbose_eval=False)
        booster.save_model(BASE/'checkpoints'/('boosted_'+target+'.ubj'))
        pred=booster.predict(matrices[2],iteration_range=(0,booster.best_iteration+1));truth=ds[target][te]
        val=float((pred.argmax(1)==truth).mean()) if target=='stage' else float(np.abs(pred-truth).mean())
        result[target]={'selected_rounds':booster.best_iteration+1,'test_metric':val}
        print(target,val,flush=True)
    result['elapsed_seconds']=time.monotonic()-start
    (BASE/'boosted_progress.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':main()
