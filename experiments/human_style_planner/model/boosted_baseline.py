"""Classical gradient-boosted cube-state + recent-turn baseline, using the same held-out solves."""
import argparse,gzip,json,time
from pathlib import Path
import numpy as np
import xgboost as xgb
import sys
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE.parent/'data'))
from cube_graph import SLOTS, NORMALS, face
RELATIONS=[face]
def histories(ds):
    a=ds['move'];sid=ds['solve_id'];p=np.full(len(a),27,dtype=int);q=p.copy()
    ix=np.flatnonzero(sid[1:]==sid[:-1])+1;p[ix]=a[ix-1];q[ix]=p[ix-1]
    return np.stack([q,p],1)
def prior(ds,h,idx):
    a=ds['move'][idx];h=h[idx];u=np.bincount(a,minlength=27)+1;u=u/u.sum()
    b=np.zeros((28,27));np.add.at(b,(h[:,1],a),1);b=(b+12*u)/(b.sum(1,keepdims=True)+12)
    t=np.zeros((28,28,27));np.add.at(t,(h[:,0],h[:,1],a),1);return np.log((t+30*b[None,:,:])/(t.sum(2,keepdims=True)+30))

def features(states,h):
    pos=np.array([r[0] for r in SLOTS]); locs=sorted(set(map(tuple,pos)))
    slots={p:np.flatnonzero((pos==p).all(1)) for p in locs}
    within=list(zip(*np.where(np.triu(RELATIONS[0]))))
    cross_edges=[];corners=[];f2l_pairs=[]
    for n in NORMALS:
        cs=[p for p in locs if np.dot(p,n)==1 and len(slots[p])==3]
        es=[p for p in locs if np.dot(p,n)==1 and len(slots[p])==2]
        corners.append(cs);cross_edges.append(es)
        f2l_pairs.append([(p,tuple(np.array(p)-n)) for p in cs])
    batches=[]
    for start in range(0,len(states),1024):
        s=states[start:start+1024]; centers=s[:,4::9]; h2=h[start:start+1024]
        target=np.repeat(centers,9,axis=1); correct=(s==target)
        ok={p:correct[:,ix].all(1) for p,ix in slots.items()}
        grouped=[s,centers,h2,np.sum(correct.reshape(-1,6,9),2)]
        # Simple classical features cover present sticker colors, hand orientation and
        # local stage progress around each possible cross face. No annotation is used.
        grouped.append(np.stack([(s[:,a]==s[:,b]) for a,b in within],1).reshape(len(s),6,-1).sum(2))
        for blocks in (cross_edges,corners):
            grouped.append(np.stack([np.sum([ok[p] for p in sub],0) for sub in blocks],1))
        grouped.append(np.stack([np.sum([ok[c]&ok[e] for c,e in pairs],0) for pairs in f2l_pairs],1))
        batches.append(np.concatenate(grouped,1).astype(np.uint8))
    return np.vstack(batches)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--rounds',type=int,default=45)
    parser.add_argument('--name',default='boosted_baseline')
    args=parser.parse_args()
    start=time.monotonic();ds=dict(np.load(BASE.parent/'data'/'human_states.npz'));h=histories(ds);split=ds['split'];move=ds['move']
    tr=np.flatnonzero(split==0);va=np.flatnonzero(split==1);te=np.flatnonzero(split==2)
    # Tune number of boosting rounds only on exactly the same fixed validation subsample as the neural heads.
    va=np.random.default_rng(107).choice(va,size=8192,replace=False)
    ng=prior(ds,h,tr)
    def dm(ix):
        return xgb.DMatrix(features(ds['state'][ix],h[ix]),label=move[ix],base_margin=ng[h[ix,0],h[ix,1]],nthread=3)
    train,val,test=(dm(x) for x in (tr,va,te))
    settings={'objective':'multi:softprob','num_class':27,'max_depth':5,'eta':.15,'tree_method':'hist',
              'max_bin':32,'subsample':.85,'colsample_bytree':.8,'nthread':3,'seed':224,'eval_metric':'mlogloss'}
    model=xgb.train(settings,train,num_boost_round=args.rounds,evals=[(val,'validation')],early_stopping_rounds=8,verbose_eval=5)
    scores=model.predict(test,iteration_range=(0,model.best_iteration+1))
    guess=np.argmax(scores,axis=1);top3=np.argpartition(scores,-3,axis=1)[:,-3:]
    truth=move[te];correct=guess==truth
    result={'classifier':'XGBoost histogram gradient boosting, human trigram residual logits','input_columns':train.num_col(),
         'config':settings,'training_rows':len(tr),'validation_rows':len(va),'test_rows':len(te),'selected_rounds':model.best_iteration+1,
         'top1':float(correct.mean()),'top3':float((top3==truth[:,None]).any(1).mean()),'move_nll':float(-np.log(scores[np.arange(len(te)),truth]).mean()),'runtime_seconds':time.monotonic()-start}
    model.save_model(BASE/'checkpoints'/(args.name+'.ubj'))
    sid=ds['solve_id'][te];graph=json.loads((BASE/'history_graph.json').read_text())['paired_by_solve']
    athletes={r['row_id']:r['athlete'] for r in map(json.loads,gzip.open(BASE.parent/'data'/'human_trajectories.jsonl.gz','rt'))}
    by_person={}
    for i in np.unique(sid):
        n,human_graph,_=graph[str(i)];tot=by_person.setdefault(athletes[i],np.zeros(2));tot+=np.array([n,human_graph-int(correct[sid==i].sum())])
    arr=np.stack(list(by_person.values()))
    w=np.random.default_rng(227).multinomial(len(arr),np.full(len(arr),1/len(arr)),size=10000);s=w@arr
    result['short_budget_graph_minus_boosted_top1']=float(arr[:,1].sum()/arr[:,0].sum())
    result['athlete_ci95_short_budget_graph_minus_boosted_top1']=np.quantile(s[:,1]/s[:,0],[.025,.975]).tolist()
    (BASE/(args.name+'.json')).write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
if __name__=='__main__':main()
