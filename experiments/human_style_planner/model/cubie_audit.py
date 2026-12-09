"""Compare frozen models on identical decisions and stratify by train/test state overlap."""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch
from history_policy import open_history_policy
from history_train import histories, predict
from train import read
from cubie_policy import geometry

BASE=Path(__file__).resolve().parent


def seen_in_training(values,train,test):
    known={a.tobytes() for a in values[train]}
    return np.fromiter((a.tobytes() in known for a in values[test]),dtype=bool,count=len(test))


def rotation_keys(states):
    """Canonicalize the center-relative state over all 24 proper symmetries."""
    sys.path.insert(0, str(BASE.parent/'data'))
    from cube_graph import INV, COLOR
    result=[]
    for lo in range(0,len(states),2048):
        batch=states[lo:lo+2048]
        relative=np.take_along_axis(batch[:,4::9].argsort(1),batch,1).astype('uint8')
        best=None
        for perm,palette in zip(INV,COLOR):
            rotated=palette[relative[:,perm]].astype('uint8')
            key=np.ascontiguousarray(rotated).view('S54').ravel()
            best=key.copy() if best is None else np.where(key<best,key,best)
        result.append(best)
    return np.concatenate(result)


def check_geometry(model,states):
    sys.path.insert(0,str(BASE.parent/'data'))
    from cube_graph import INV,GOAL
    groups,pairs,axes,_=geometry(True)
    _,wrong,_,_=geometry(False)
    assert len(np.unique(pairs,axis=0))==24
    assert np.array_equal(np.sort(pairs,axis=0),np.sort(wrong,axis=0))
    assert not(set(map(tuple,pairs))&set(map(tuple,wrong)))
    boards=torch.from_numpy(GOAL[INV].copy())
    x,centers=model.encode(boards)
    assert torch.all(x==model.goal_faces)
    # Reconstruct all observed stickers from oriented pieces and the six centers:
    # this catches inverse-grip and face order errors even away from solved.
    sample=states[::max(1,len(states)//512)][:512]
    xp,centers=model.encode(sample)
    absolute=centers.gather(1,xp.flatten(1)).reshape_as(xp)
    out=torch.zeros_like(sample)
    out[:,4::9]=centers.to(out.dtype)
    for j,g in enumerate(groups):
        out[:,g]=absolute[:,j].to(out.dtype)
    assert torch.equal(out,sample)
    # The same two side faces of each physical corner and edge must meet.
    for i,(c,e) in enumerate(pairs):
        assert np.array_equal(groups[c][axes[i]]//9,groups[e,:2]//9)
    return dict(physical_pair_links=len(pairs),common_links_in_rewired=0,solved_grips_checked=len(boards),
                sticker_roundtrips_checked=len(sample))


def main(args):
    torch.set_num_threads(args.threads)
    ds=read(BASE.parent/'data/human_states.npz');hist=histories(ds)
    tr=np.flatnonzero(ds['split'].numpy()==0);te=np.flatnonzero(ds['split'].numpy()==2)
    state=ds['state'].numpy(); h=hist.numpy().astype('uint8')
    # Raw orientation is part of the task; an exact repeated decision includes
    # the observed sticker state and both past moves. No next move in the key.
    ids=np.concatenate((state,h),axis=1)
    seen=seen_in_training(ids,tr,te)
    state_seen=seen_in_training(state,tr,te)
    keys=rotation_keys(state[np.r_[tr,te]])
    known=set(keys[:len(tr)])
    orbit_seen=np.fromiter((k in known for k in keys[len(tr):]),dtype=bool,count=len(te))
    assert np.all(~state_seen | orbit_seen)
    people={r['row_id']:r['athlete'] for r in map(json.loads,gzip.open(BASE.parent/'data/human_trajectories.jsonl.gz','rt'))}
    actors=np.array([people[s] for s in ds['solve_id'][te].numpy()])
    names,index=np.unique(actors,return_inverse=True)
    weights=np.random.default_rng(288).multinomial(len(names),np.full(len(names),1/len(names)),size=8000)
    yt=ds['move'][te].numpy();st=ds['stage'][te].numpy();rem=ds['remaining'][te].numpy()
    models={}
    methods=['cubie_graph','cubie_rewired','history_graph_long','boosted']
    if args.new_trees: methods.append('cubie_tree')
    if args.extended: methods.extend(['cubie_graph_extended','cubie_rewired_extended'])
    if args.ensemble: methods.extend(['cubie_graph_ensemble','cubie_rewired_ensemble'])
    for name in methods:
        if name in ('boosted','cubie_tree'):
            from boosted_policy import BoostedPolicy
            with BoostedPolicy(BASE/'checkpoints',sys.executable, family='cubie' if name=='cubie_tree' else 'sticker') as policy:
                output=[policy.predict(state[ix],h[ix]) for ix in np.array_split(te,45)]
            move,stage,d=(np.concatenate(x) for x in zip(*output))
        else:
            model=open_history_policy(BASE/'checkpoints'/(name+'.pt'))
            move,stage,d=(x.numpy() for x in predict(model,ds,hist,te))
        models[name]=dict(top1=move.argmax(1)==yt,top3=(np.argpartition(move,-3,axis=1)[:,-3:]==yt[:,None]).any(1),
                          stage=stage.argmax(1)==st,remaining=np.abs(d-rem),nll=-move[np.arange(len(te)),yt])
    masks={'all':np.ones(len(te),bool),'state_history_seen':seen,'state_history_novel':~seen,
           'state_novel':~state_seen,'rotation_class_novel':~orbit_seen,'cross':st==0,'pairs':(st>0)&(st<5),'last_layer':st>=5}
    report={'definition':'Seen means exact observed state and both previous moves in the human policy training fold. A sticker-only novelty slice excludes every observed state present in training regardless of past moves.',
            'train_n':len(tr),'test_n':len(te),'athletes':len(names),'geometry':check_geometry(open_history_policy(BASE/'checkpoints/cubie_graph.pt'),ds['state'][te]),
            'subgroups':{}}
    target = 'cubie_graph_extended' if args.extended else 'cubie_graph'
    if args.ensemble: target='cubie_graph_ensemble'
    report['reference_model'] = target
    report['rotation_class_test'] = 'Center-relative cube state modulo all 24 proper cube rotations with consistent color and slot relabeling, regardless of move history.'
    for group,mask in masks.items():
        out={'n':int(mask.sum()),'metrics':{},'graph_minus_control':{}}
        aid=index[mask]
        totals=weights@np.bincount(aid,minlength=len(names))
        for method,metrics in models.items():
            out['metrics'][method]={k:float(v[mask].mean()) for k,v in metrics.items()}
            if method==target:
                continue
            diffs={}
            for k,obs in metrics.items():
                delta=models[target][k][mask].astype(float)-obs[mask].astype(float)
                counts=np.bincount(aid,delta,minlength=len(names))
                ci=np.quantile((weights@counts)/totals,[.025,.975])
                diffs[k]=[float(delta.mean()),*map(float,ci)]
            out['graph_minus_control'][method]=diffs
        report['subgroups'][group]=out
    suffix = '_ensemble' if args.ensemble else ('_extended' if args.extended else '')
    (BASE/('cubie_audit'+suffix+'.json')).write_text(json.dumps(report,indent=2))
    print([(group,v['n'],[round(x['top1'],4) for x in v['metrics'].values()]) for group,v in report['subgroups'].items()])
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--new-trees',action='store_true')
    parser.add_argument('--extended',action='store_true')
    parser.add_argument('--ensemble',action='store_true')
    main(parser.parse_args())
