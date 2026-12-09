"""Average the frozen policy over the four exactly equivalent U/R coordinate choices."""
from pathlib import Path
import argparse,json,time
import numpy as np
import torch
from classical import boosted,metrics,classical
from train_macro import MacroNet,SIZES


def mapping(swap,reverse):
    # For each node in a new coordinate system, identify the same physical
    # path in the old coordinates, including all of its ordered continuations.
    acts=np.array([3,4,5,0,1,2]) if swap else np.arange(6)
    if reverse: acts=acts[[2,1,0,5,4,3]]
    levels=[acts]
    k=np.array([2,1,0]) if reverse else np.arange(3)
    for _ in range(3):
        levels.append(3*levels[-1][:,None]+k[None,:])
        levels[-1]=levels[-1].ravel()
    ix=np.concatenate([v+s for v,s in zip(levels,[0,6,24,78])])
    return acts,ix


def votes(scorer,x,g):
    out=[]
    for swap,rev in [(False,False),(False,True),(True,False),(True,True)]:
        a,ix=mapping(swap,rev)
        ng=((g&1)<<1)|((g&2)>>1) if swap else g
        xs=x[:,ix]
        scores=scorer(xs,ng)
        out.append(scores[:,a])
    return np.stack(out)


def net_scorer(net):
    def model(x,g):
        scores=[]
        with torch.inference_mode():
            for start in range(0,len(x),384):
                q,_=net(torch.from_numpy(x[start:start+384]),torch.as_tensor(g[start:start+384],dtype=torch.long))
                scores.append(q.numpy())
        return np.concatenate(scores)
    return model

def main(args):
    torch.set_num_threads(3)
    import joblib
    from threadpoolctl import threadpool_limits
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    frozen=json.loads((args.baseline/'baseline.json').read_text())
    scores={}
    val={}
    for kind in args.models:
        if kind in ('graph','rewired','shared','typed','typed_rewired'):
            if kind.startswith('typed'):
                from typed import Typed
                net=Typed(kind,24)
            else:
                net=MacroNet(kind,24)
            net.load_state_dict(torch.load(args.weights/(kind+'.pt'),map_location='cpu',weights_only=True))
            scorer=net_scorer(net.eval())
        elif kind=='boosted':
            booster=joblib.load(args.baseline/'boosted.joblib')
            t=frozen['boosted']['chosen'][1]
            scorer=lambda x,g:boosted(booster,x,g,t)
        else:
            config=frozen['classical']['validation'][1]
            scorer=lambda x,g:classical(x,g,config)
        for split in ('validation','test'):
            with np.load(args.data/(split+'.npz')) as z:
                x=z['x'];y=z['y'];g=np.tile(np.arange(4),len(z['board']))
            with threadpool_limits(limits=3):
                sc=votes(scorer,x,g)
            q=sc.mean(0)
            key=kind+'-'+split
            scores[key]=q
            val[key]=dict(identity=metrics(sc[0],y),four=metrics(q,y))
            print(key,val[key],flush=True)
    if 'graph' in args.models and 'boosted' in args.models:
        y=np.load(args.data/'validation.npz')['y']
        grid=[]
        for a in np.arange(0,1.01,.1):
            q=a*scores['graph-validation']+(1-a)*scores['boosted-validation']
            grid.append((metrics(q,y),float(a)))
        v,a=min(grid,key=lambda r:r[0]['ce'])
        q=a*scores['graph-test']+(1-a)*scores['boosted-test']
        val['fusion']=dict(grid=grid,chosen=a,validation=v,test=metrics(q,np.load(args.data/'test.npz')['y']))
        scores['fusion-test']=q
    (out/'vote.json').write_text(json.dumps(val,indent=2))
    np.savez_compressed(out/'vote_predictions.npz',**scores)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('data','weights','baseline','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--models',nargs='+',default=['boosted','graph','shared','rewired'])
    main(p.parse_args())
