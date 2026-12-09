"""Select a two-seed mixture on development actions, then evaluate the fixed test fold."""
import json
from pathlib import Path
import numpy as np
import torch
from cubie_policy import CubieEnsemble
from history_policy import open_history_policy
from history_train import histories,predict
from train import read,sample,summarize

HERE=Path(__file__).resolve().parent


def main():
    torch.set_num_threads(2)
    ds=read(HERE.parent/'data/human_states.npz')
    h=histories(ds)
    split=ds['split'].numpy()
    val=sample(np.flatnonzero(split==1),8192,np.random.default_rng(107))
    test=np.flatnonzero(split==2)
    for name,edge in [('cubie_graph',True),('cubie_rewired',False)]:
        # First member may use more steps only if its own training-fold-selected
        # checkpoint attains a lower validation NLL than the original fit.
        first=[];val_preds=[]
        for option in (name,name+'_extended'):
            model=open_history_policy(HERE/'checkpoints'/(option+'.pt'))
            val_pred=predict(model,ds,h,val)
            first.append(summarize(val_pred,ds,val,False)['move_nll'])
            val_preds.append(val_pred)
        ix=int(np.argmin(first))
        first_name=(name,name+'_extended')[ix]
        second_name=name+'_seed738'
        second=open_history_policy(HERE/'checkpoints'/(second_name+'.pt'))
        second_val=predict(second,ds,h,val)
        truth=ds['move'][val].long()
        a=val_preds[ix][0].exp()[np.arange(len(val)),truth]
        b=second_val[0].exp()[np.arange(len(val)),truth]
        grid=np.linspace(0,1,21)
        nll=[float(-torch.log((1-v)*a+v*b).mean()) for v in grid]
        alpha=float(grid[int(np.argmin(nll))])
        final=CubieEnsemble(use_edges=edge, fraction=alpha)
        final.members[0].load_state_dict(open_history_policy(HERE/'checkpoints'/(first_name+'.pt')).state_dict())
        final.members[1].load_state_dict(second.state_dict())
        outname=name+'_ensemble'
        torch.save(dict(config=final.config,state_dict=final.state_dict()),HERE/'checkpoints'/(outname+'.pt'))
        test_out=summarize(predict(final,ds,h,test),ds,test)
        summary=dict(members=[first_name,second_name],seed738_weight=alpha,validation_grid=list(map(float,grid)),
            validation_nll=nll,member_validation_nll=[first[ix],float(-torch.log(b).mean())],test=test_out)
        (HERE/(outname+'.json')).write_text(json.dumps(summary,indent=2))
        print(outname,alpha,first_name,[(k,round(v,4)) for k,v in test_out.items() if isinstance(v,(float,int))],flush=True)
if __name__=='__main__':
    main()
