"""Fit a single probability-mixture weight on validation and freeze it for test."""
import gzip,json
import numpy as np
import torch
from history_train import BASE,read,histories,predict
from history_policy import open_history_policy
from boosted_policy import load_boosted_policy
def main():
    torch.set_num_threads(2)
    ds=read(BASE.parent/'data'/'human_states.npz');h=histories(ds);fold=ds['split'].numpy()
    va=np.random.default_rng(107).choice(np.flatnonzero(fold==1),8192,replace=False);te=np.flatnonzero(fold==2)
    indices=np.r_[va,te];ids=np.arange(len(indices));y=ds['move'][indices].numpy()
    with load_boosted_policy() as tree:
        B=np.vstack([tree.predict(ds['state'][group].numpy(),h[group].numpy())[0] for group in np.array_split(indices,100)])
    boosted=np.exp(B)
    best=lambda p: (p.argmax(1)==y)[len(va):]
    def rows(p):
        p=p[len(va):];target=y[len(va):]
        return {'top1':p.argmax(1)==target,'top3':(np.argpartition(p,-3,axis=1)[:,-3:]==target[:,None]).any(1),'nll':-np.log(p[np.arange(len(target)),target])}
    per_model={'trees':rows(boosted)}
    predictions={'trees':best(boosted)}
    metrics={'trees':{'top1':float(predictions['trees'].mean())}}
    for name in ['history_graph_long','history_self_long']:
        mod=open_history_policy(BASE/'checkpoints'/(name+'.pt'));logp,_,_=predict(mod,ds,h,indices);g=logp.exp().numpy()
        bw=0.;loss=float('inf')
        for w in np.linspace(0,1,41):
            p=(1-w)*boosted[ids[:len(va)],y[:len(va)]]+w*g[ids[:len(va)],y[:len(va)]]
            val=-np.log(p).mean()
            if val<loss:loss=val;bw=w
        P=(1-bw)*boosted+bw*g
        predictions[name]=best(P);per_model[name]=rows(P)
        metrics[name]=dict(neural_probability_weight=float(bw),validation_nll=float(loss),test_nll=float(-np.log(P[ids[len(va):],y[len(va):]]).mean()),
            top1=float(predictions[name].mean()),top3=float((np.argpartition(P[len(va):],-3,axis=1)[:,-3:]==y[len(va):,None]).any(1).mean()))
    actors={r['row_id']:r['athlete'] for r in map(json.loads,gzip.open(BASE.parent/'data'/'human_trajectories.jsonl.gz','rt'))}
    people=np.array([actors[k] for k in ds['solve_id'][te].numpy()]);levels,ix=np.unique(people,return_inverse=True)
    boot=np.random.default_rng(123).multinomial(len(levels),np.full(len(levels),1/len(levels)),size=10000)
    sizes=boot@np.bincount(ix);comparisons={}
    for other in ('trees','history_self_long'):
        diffs={}
        for met in ('top1','top3','nll'):
            delta=per_model['history_graph_long'][met].astype(float)-per_model[other][met]
            cuts=np.quantile((boot@np.bincount(ix,delta))/sizes,[.025,.975])
            diffs[met]={'difference':float(delta.mean()),'athlete_ci95':cuts.tolist()}
        comparisons['trees_plus_graph_minus_'+other]=diffs
    result={'validation_decisions':len(va),'test_decisions':len(te),'models':metrics,'paired_comparisons':comparisons}
    (BASE/'blend.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
if __name__=='__main__':main()
