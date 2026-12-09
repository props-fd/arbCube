"""Verify saved predictions against exact labels; uncertainty resamples boards."""
import argparse,json
from pathlib import Path
import sys
import numpy as np
import torch
from classical import boosted,metrics
from train_macro import MacroNet,metric

HERE=Path(__file__).resolve().parent

def stats(y,all_q,group=None):
    y=y.reshape(-1,4,6)
    hits={k:np.take_along_axis(y,v.argmax(-1).reshape(-1,4,1),2).squeeze(-1).astype(float) for k,v in all_q.items()}
    values={k:dict(count=int(h.sum()),acc=h.mean(),by_grammar=h.mean(0).tolist()) for k,h in hits.items()}
    main=hits['graph']
    ids=np.arange(len(main)) if group is None else group
    sizes=np.bincount(ids)
    for k,h in hits.items():
        delta=(main-h).mean(1)
        sums=np.bincount(ids,weights=delta)
        rng=np.random.default_rng(113)
        rows=[]
        for _ in range(40):
            ix=rng.integers(len(sums),size=(125,len(sums)))
            rows.append(sums[ix].sum(1)/sizes[ix].sum(1))
        values[k]['graph_minus_pp']=[100*delta.mean(),*(100*np.quantile(np.concatenate(rows),[.025,.975]))]
    return values

def main(args):
    sys.path.insert(0,str(args.drill))
    import symmetry,prepare
    prepare.transitions(args.drill.parent)
    from features import extractor
    extract=extractor(args.drill)
    torch.set_num_threads(3)
    from live import Policy
    pol=Policy(args.drill,args.weights,args.baseline)
    base=np.load(args.baseline/'baseline_predictions.npz')
    depth=np.load(args.baseline/'depth_predictions.npz')
    refs={}
    sets={n:np.load(args.drill/'dataset'/(n+'.npz')) for n in ('train','validation','test')}
    group_train=set(symmetry.signatures(sets['train'],args.drill.parent))|set(symmetry.signatures(sets['validation'],args.drill.parent))
    sig=symmetry.signatures(sets['test'],args.drill.parent)
    keep=np.array([x not in group_train for x in sig])
    _,groups=np.unique(np.array(sig,dtype='V54')[keep],return_inverse=True)
    gpu=np.load(args.weights/'predictions.npz')
    pred={k:gpu[k] for k in ('graph','shared','rewired')}
    pred.update({k:base[k] for k in ('boosted','classical')})
    pred.update({'depth_'+k:depth[k] for k in ('5','6')})
    y=sets['test']['y']
    ref=stats(y,pred)
    refs['test']=ref
    refs['symmetry_disjoint']=stats(y[keep],{k:v.reshape(-1,4,6)[keep] for k,v in pred.items()},groups)
    refs['symmetry_disjoint']['boards']=int(keep.sum())
    new_models = ('graph','shared','rewired')
    # Re-evaluate all three portable CUDA checkpoints locally and cross-check
    # the archived GPU logits, allowing only numerical-tie disagreements.
    x=extract(np.repeat(sets['test']['board'],4),np.tile(np.arange(4,dtype='u1'),len(sets['test']['board'])))
    g=np.tile(np.arange(4,dtype='u1'),len(x)//4)
    checks={}
    for k in new_models:
        q=np.concatenate([pol.score(k,x[s:s+384],g[s:s+384]) for s in range(0,len(x),384)])
        upstream=gpu[k]
        ch=upstream.argmax(1)
        margin=(q.max(1)-q[np.arange(len(q)),ch])
        checks[k]=dict(argmax_disagreements=int((q.argmax(1)!=ch).sum()),max_cpu_logit_gap=float(margin.max()),
                       max_logit_difference=float(np.max(np.abs(upstream-q))))
        if margin.max()>.02: raise RuntimeError(str(checks))
    (args.out.with_name('checkpoint_replay.json')).write_text(json.dumps(checks,indent=2))
    if args.panel:
        from deeper import engine
        from classical import convert
        with np.load(args.panel) as h:
            b=np.repeat(h['board'],4);g=np.tile(np.arange(4,dtype='u1'),len(b)//4);y=h['y']
            depths=h['d'][:,3]
        x=extract(b,g)
        pred={}
        for k in ('classical','shared','graph','rewired','boosted'):
            pred[k]=np.concatenate([pol.score(k,x[s:s+384],g[s:s+384]) for s in range(0,len(x),384)])
        engine_=engine(args.drill)
        for d in (5,6):
            v=engine_(b,g,d)
            pred[f'depth_{d}']=-2*convert(v[:,:,0,0],g)
        refs['hard']=stats(y,pred)
        for d in (12,13,14):
            k=depths==d
            refs[f'd{d}']=stats(y[k],{l:v.reshape(-1,4,6)[k] for l,v in pred.items()})
        np.savez_compressed(args.out.with_name('hard_predictions.npz'),board=b[::4],y=y,**pred)
    args.out.write_text(json.dumps(refs,indent=2))
    for k,r in refs.items():
        print(k,{s:round(float(v['acc']),4) for s,v in r.items() if isinstance(v,dict)},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('drill','baseline','weights','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--panel',type=Path)
    main(p.parse_args())
