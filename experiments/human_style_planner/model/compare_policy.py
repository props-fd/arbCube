"""Paired actor-clustered uncertainty for human-style prediction metrics."""
import gzip,json
from pathlib import Path
import numpy as np
import torch
from history_train import read,histories,predict
from history_policy import open_history_policy
def main():
    b=Path(__file__).resolve().parent
    torch.set_num_threads(2)
    d=read(b.parent/'data'/'human_states.npz');h=histories(d)
    te=np.flatnonzero(d['split'].numpy()==2); y=d['move'][te].long();s=d['stage'][te].long();cost=d['remaining'][te].float()
    people={r['row_id']:r['athlete'] for r in map(json.loads,gzip.open(b.parent/'data'/'human_trajectories.jsonl.gz','rt'))}
    keys=np.array([people[i] for i in d['solve_id'][te].numpy()]); actors,ix=np.unique(keys,return_inverse=True)
    models={}
    for name in ['history_graph','history_self','history_10pct','history_50pct']:
        mod=open_history_policy(b/'checkpoints'/(name+'.pt'))
        m,st,c=predict(mod,d,h,te)
        models[name]=dict(top1=(m.argmax(1)==y).float().numpy(),top3=(m.topk(3).indices==y[:,None]).any(1).float().numpy(),stage_accuracy=(st.argmax(1)==s).float().numpy(),remaining_mae=(c-cost).abs().numpy())
        if name=='history_graph':
            p=mod.prior[h[te,0],h[te,1]]
            models['markov']=dict(top1=(p.argmax(1)==y).float().numpy(),top3=(p.topk(3).indices==y[:,None]).any(1).float().numpy())
    rng=np.random.default_rng(581)
    weights=rng.multinomial(len(actors),np.full(len(actors),1/len(actors)),size=10000)
    sizes=weights@np.bincount(ix,minlength=len(actors))
    comparisons={}
    for name in models.keys()-{'history_graph'}:
        comparison={}
        for met in models[name]:
            delta=models['history_graph'][met]-models[name][met]
            boot=(weights @ np.bincount(ix,delta,minlength=len(actors)))/sizes
            comparison[met]={'difference':float(delta.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist()}
        comparisons['history_graph_minus_'+name]=comparison
    res={'n_athletes':len(actors),'n_test_moves':len(te),'n_test_solves':len(np.unique(d['solve_id'][te].numpy())),'comparisons':comparisons}
    (b/'paired_intervals.json').write_text(json.dumps(res,indent=2))
    print(json.dumps(res))
if __name__=='__main__':main()
