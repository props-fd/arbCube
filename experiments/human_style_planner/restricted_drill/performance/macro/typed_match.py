"""Train a grouped classical distance model with the neural models' depth targets."""
import argparse,json
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from classical import grouped,convert,cost_for,metrics,table

def main(a):
    a.out.mkdir(exist_ok=True,parents=True)
    sets={n:np.load(a.data/(n+'.npz')) for n in ('train','validation','test')}
    # The shortest path DAG at depth d tells us optimal actions have distance d.
    # Non-optimal actions have d+1 or d+2. The simple ordinal target d+2 is
    # explicitly approximate and uses no extra teacher access.
    banks={}
    for n,z in sets.items():
        g=np.tile(np.arange(4),len(z['board']))
        x=z['x']; y=z['y']
        from classical import tree_features
        val=cost_for(g)[0]==1
        xt=[];lb=[]
        for i in range(0,len(x),1500):
            xt.append(tree_features(x[i:i+1500],g[i:i+1500])[val[i:i+1500]])
            q,_=table(x[i:i+1500],g[i:i+1500],0)
            lb.append(convert(q,g[i:i+1500]))
        banks[n]=(np.concatenate(xt),np.concatenate(lb),val,y,z['d'])
    xx,b,v,y,d=banks['train'];target=d[:,None]+2.*(1-y)-b
    model=HistGradientBoostingRegressor(max_iter=180,max_leaf_nodes=39,learning_rate=.12,early_stopping=False,
               l2_regularization=1.,random_state=318)
    with threadpool_limits(limits=2):
        model.fit(xx,target[v])
    joblib.dump(model,a.out/'boost_value.joblib')
    out={}
    for name in ('validation','test'):
        xx,b,valid,y,d=banks[name];q=-b.copy()
        with threadpool_limits(limits=2):q[valid]-=model.predict(xx)
        if name=='validation':t=min((metrics(q*t,y)['ce'],t) for t in (.5,1,2,3,4))[1]
        out[name]=metrics(q*t,y)
        out['temperature']=t
        np.save(a.out/(name+'.npy'),q*t)
        print(name,t,out[name],flush=True)
    (a.out/'summary.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    main(p.parse_args())
