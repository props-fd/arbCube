"""Pair a dense MLP with the physical GNN at equal single, ensemble and retrieval budgets."""
import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from flat_policy import FlatPieceMLP, encode
from train_flat import HERE


class RowEncoder:
    def __init__(self, keys):
        self.keys=keys

    def encode(self,rows,history):
        return self.keys[rows]


def make_index(keys,train_rows,y,h,device):
    from memory_policy import NeighborIndex
    from context_policy import prepare

    class IndexedKeys(NeighborIndex):
        def __init__(self):
            self.prepare=prepare
            self.encoder=RowEncoder(keys)
            self.device=device
            self.classes=np.bincount(y[train_rows],minlength=27)+1.
            self.classes/=self.classes.sum()
            self.buckets={}
            for previous in np.unique(h[train_rows,-1]):
                rows=train_rows[h[train_rows,-1]==previous]
                self.buckets[int(previous)]=(torch.as_tensor(keys[rows],device=device),y[rows])
    return IndexedKeys()


def member(net,graph,boards,x,history,rows,keep_keys):
    pred=[]
    keys=[]
    if graph and keep_keys:
        hook=net.readout.register_forward_hook(lambda _,__,v:keys.append(F.normalize(v.float(),dim=1).cpu().numpy()))
    for ii in rows.split(512):
        if graph:
            logits=net(boards[ii],history[ii])[0]
        else:
            z=net.features(*(v[ii] for v in x))
            if keep_keys:
                keys.append(F.normalize(z.float(),dim=1).cpu().numpy())
            logits=net.move(z)+net.prior[history[ii,0],history[ii,1]]
        pred.append(logits.softmax(1).cpu().numpy())
    if graph and keep_keys:
        hook.remove()
    return np.concatenate(pred),np.concatenate(keys) if keep_keys else None


def mix_weight(p,q,y):
    i=np.arange(len(y))
    grid=np.linspace(0,1,21)
    loss=[-np.log((1-v)*p[i,y]+v*q[i,y]).mean() for v in grid]
    return float(grid[np.argmin(loss)])


@torch.inference_mode()
def compare(args):
    root=args.root.resolve()
    sys.path[:0]=[str(root/'model'),str(root/'graph_memory'),str(root/'temporal_policy')]
    from cubie_policy import geometry
    from history_policy import open_history_policy
    from history_train import histories
    from train import read, sample
    from evaluate_memory import tune
    ds=read(root/'data/human_states.npz')
    s=ds['state'].numpy()
    y=ds['move'].numpy()
    ys=ds['stage'].numpy()
    solve=ds['solve_id'].numpy()
    split=ds['split'].numpy()
    tr=np.flatnonzero(split==0)
    va=sample(np.flatnonzero(split==1),8192,np.random.default_rng(107))
    memval=sample(np.flatnonzero(split==1),16384,np.random.default_rng(9781))
    te=np.flatnonzero(split==2)
    h=histories(ds).numpy()
    audit=np.load(root/'graph_memory/results/decision_audit.npz')
    np.testing.assert_array_equal(te,audit['rows'])
    with gzip.open(root/'data/human_trajectories.jsonl.gz','rt') as stream:
        lookup={r['row_id']:r['athlete'] for r in map(json.loads,stream)}
    _,actor=np.unique([lookup[i] for i in solve[te]],return_inverse=True)
    np.testing.assert_array_equal(actor,audit['athlete'])

    device=args.device
    torch.set_num_threads(2)
    board=torch.as_tensor(s,device=device)
    hist=torch.as_tensor(h,device=device)
    x=tuple(torch.as_tensor(v,device=device) for v in (*encode(s,geometry),h))
    all_rows=torch.arange(len(s),device=device)
    scores={}
    settings={}
    for graph in (True,False):
        name='graph' if graph else 'mlp'
        probs=[]
        for seed in (737,738):
            if graph:
                suffix='' if seed==737 else '_seed738'
                net=open_history_policy(root/f'model/checkpoints/cubie_graph{suffix}.pt',device=device)
            else:
                net=FlatPieceMLP().to(device)
                net.load_state_dict(torch.load(args.output/f'seed{seed}.pt',map_location=device,weights_only=True))
            net.eval()
            prob, embedding=member(net,graph,board,x,hist,all_rows,seed==737)
            if seed==737:
                keys=embedding
            probs.append(prob)
            scores[f'{name}_seed{seed}']=prob[te]
        w=mix_weight(probs[0][va],probs[1][va],y[va])
        base=(1-w)*probs[0]+w*probs[1]
        scores[name+'_ensemble']=base[te]
        idx=make_index(keys,tr,y,h,device)
        v_neighbors=idx.neighbors(memval,h[memval])
        selected=tune(idx,v_neighbors,y[memval],base[memval])
        test_neighbors=idx.neighbors(te,h[te])
        retrieval=idx.probabilities(test_neighbors,selected['k'],selected['temperature'])
        beta=selected['weight']
        scores[name+'_retrieval']=(1-beta)*base[te]+beta*retrieval
        scores[name+'_neighbors']=retrieval
        settings[name]=dict(seed738_fraction=w,retrieval=selected,
                            parameters=sum(v.numel() for v in net.parameters()))
        if name=='graph':
            assert abs((scores['graph_ensemble'].argmax(1)==y[te]).mean()
                       -json.loads((root/'model/cubie_graph_ensemble.json').read_text())['test']['top1'])<.0003
        print(name,settings[name],flush=True)
        del keys,idx,probs,net
    n=len(np.unique(actor))
    weights=np.random.default_rng(288).multinomial(n,np.full(n,1/n),size=8000)
    result={}
    masks={'all':np.ones(len(te),bool),'novel_direct':audit['direct_novel'],'cross':ys[te]==0,
           'first_two_layers':(ys[te]>0)&(ys[te]<5),'last_layer':ys[te]>=5}
    for group,mask in masks.items():
        player=actor[mask]
        labels=y[te][mask]
        ns=np.bincount(player,minlength=n)
        denom=weights@ns
        metrics={}
        correct={}
        for arm,prob in scores.items():
            local=prob[mask]
            correct[arm]=local.argmax(1)==labels
            metrics[arm]=dict(top1=float(correct[arm].mean()),
                top3=float((np.argpartition(local,-3,axis=1)[:,-3:]==labels[:,None]).any(1).mean()),
                nll=float(-np.log(local[np.arange(len(local)),labels].clip(1e-30)).mean()))
        intervals={}
        for sam in ['seed737','seed738','ensemble','retrieval','neighbors']:
            delta=correct['graph_'+sam].astype(float)-correct['mlp_'+sam]
            bins=np.bincount(player,weights=delta,minlength=n)
            ratios=(weights@bins)[denom>0]/denom[denom>0]
            intervals[sam]=dict(delta=float(delta.mean()),ci95=np.quantile(ratios,[.025,.975]).tolist())
        result[group]=dict(n=int(mask.sum()),people=int((ns>0).sum()),metrics=metrics,graph_minus_mlp=intervals)
    fit=dict(training_rows=len(tr),test_rows=len(te),ensemble_validation_rows=len(va),
             memory_validation_rows=len(memval),settings=settings,subsets=result,device=device)
    (args.output/'comparison.json').write_text(json.dumps(fit,indent=2)+'\n')
    np.savez_compressed(args.output/'decision_audit.npz',rows=te,athlete=actor,direct_novel=masks['novel_direct'],
                        **{name:prob.argmax(1)==y[te] for name,prob in scores.items()})
    for group in masks:
        print(group,{k:round(v['top1'],6) for k,v in result[group]['metrics'].items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE.parent)
    p.add_argument('--output',type=Path,default=HERE/'results')
    p.add_argument('--device',choices=('mps','cuda','cpu'),default='mps')
    compare(p.parse_args())
