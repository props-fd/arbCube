"""Follow the top legal turn without search; replay complete whole-cube solutions."""
import argparse
import gzip
from tapes import writing
import json
from pathlib import Path
import sys
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from runtime import inference_bank as bank_for
from planner import get_obs,INV,NAMES

def make_scorer(kind, a):
    if kind.startswith('residual_'):
        sys.path.insert(0,str(a.pattern));from residual import Residual
        from depth_live import observation
        tag=kind[9:]
        ck=torch.load(a.residual_weights/(tag+'.pt'),map_location='cpu',weights_only=True)
        net=Residual(ck['kind']);net.load_state_dict(ck['state']);net.eval()
        def residual_score(b,g,x):
            data=observation(b,g,x,size=3)
            with torch.inference_mode():return net(torch.as_tensor(data))[0].numpy()
        return residual_score
    if kind in ('ceil_six','ceil_balanced'):
        sys.path.insert(0,str(a.pattern));from classical_live import init_symmetry_ceiling
        return init_symmetry_ceiling(3 if kind=='ceil_six' else 'balanced')
    if kind=='big_boost_reg':
        sys.path.insert(0,str(a.pattern));from depth_live import init_policy
        return init_policy(kind='boost',controls=a.depth_controls,size=3)
    if kind=='wide_boost':
        sys.path.insert(0,str(a.pattern));from depth_live import init_policy
        return init_policy(kind='boost',controls=a.depth_controls,size=3)
    if kind.startswith('wide_'):
        sys.path.insert(0,str(a.pattern));from depth_live import init_policy
        return init_policy(a.depth_weights/(kind[5:]+'.pt'),size=3)
    if kind.startswith('big_'):
        sys.path.insert(0,str(a.pattern));from depth_live import init_policy
        tag=kind[4:]
        return init_policy(kind=tag,controls=a.depth_controls,size=3) if tag in ('hand','boost') else init_policy(a.depth_weights/(tag+'.pt'),size=3)
    if kind.startswith('depth_'):
        sys.path.insert(0,str(a.pattern));from depth_live import init_policy
        tag=kind[6:]
        return init_policy(kind=tag,controls=a.depth_controls) if tag in ('hand','boost') else init_policy(a.depth_weights/(tag+'.pt'))
    if kind.startswith('select_'):
        from calibrated import init;return init(kind[7:],a)
    if kind.startswith('sym_'):
        sys.path.insert(0,str(a.pattern));from symmetry_policy import init_policy
        mode=kind[4:]
        return init_policy(classical=True) if mode=='classical' else init_policy(a.sym_weights/(mode+'.pt'))
    if kind.startswith('pattern_'):
        from piece_policy import init
        from types import SimpleNamespace
        fn,_=init(kind,SimpleNamespace(piece_dir=a.pattern,piece_weights=a.pattern_weights))
        return lambda b,g,x:fn(b,g,x)[1]
    if kind=='macro_broad':kind='macro_typed'
    if kind.startswith('macro_'):
        from full_macro import init
        from types import SimpleNamespace
        fn,_=init(kind,SimpleNamespace(piece_dir=a.macro,piece_weights=a.macro_weights,drill=a.drill))
        return lambda b,g,x:fn(b,g,x)[1]
    if kind.startswith('dual_'):
        import importlib.util
        spec=importlib.util.spec_from_file_location('live_dual',a.dual_plugin)
        plug=importlib.util.module_from_spec(spec);spec.loader.exec_module(plug)
        return plug.init(kind[5:],a)
    if kind in ('matched_pdb','strong_pdb'):
        sys.path.insert(0,str(a.pattern));from classical_live import init_policy
        return init_policy('reallocated' if kind=='matched_pdb' else 'large')
    from evaluate import load_models,freeze
    model=load_models(a.drill/'results',freeze(a.drill/'results'))[kind]
    return lambda b,g,x:model(x)
def rollout(bank,endgame,score,b,g,cap,shallow=None):
    board=b.copy(); n=len(b); sols=[None]*n; paths=[[] for _ in b]
    seen=[set() for _ in b]; queries=np.zeros(n,np.int16)
    on=list(range(n))
    while on:
        ids=[]
        for i in on:
            key=int(board[i]);suffix=endgame[int(g[i])].get(key)
            if suffix is not None:
                if len(paths[i])+len(suffix)<=cap:sols[i]=paths[i]+list(suffix)
            elif len(paths[i])<cap and key not in seen[i]:
                seen[i].add(key);ids.append(i)
        if not ids:break
        ids=np.asarray(ids);bbs=board[ids];gg=g[ids]
        # Group identical states under the same grammar at each step.
        key=bbs*8+gg.astype(np.uint64)
        uniq,ix,pos=np.unique(key,return_index=True,return_inverse=True)
        moves=np.empty(len(ix),np.uint8);children=np.empty(len(ix),np.uint64)
        for lo in range(0,len(ix),512):
            sl=slice(lo,lo+512);b0=bbs[ix[sl]];g0=gg[ix[sl]]
            x,nxt=get_obs(bank,b0,g0);logit=score(b0,g0,x)
            if shallow is not None:
                gate=1+x[:,:,0].max(-1).min(1)<=6
                if gate.any():logit[gate]=shallow(b0[gate],g0[gate],x[gate])
            masked=np.where(x[:,:,0,0]!=255,logit,-1e7)
            if not np.isfinite(masked).all():raise ValueError('Invalid policy score')
            m=masked.argmax(1)
            moves[sl]=m;children[sl]=nxt[np.arange(len(m)),m]
        board[ids]=children[pos]; queries[ids]+=1
        for i,m in zip(ids,moves[pos]):paths[i].append(int(m))
        on=ids.tolist()
    return sols,queries

def run(a):
    sys.path.insert(0,str(a.drill));from hybrid_plan import bridge
    bank,goal=bank_for(a.drill); eg=bridge(bank,goal,4)
    from cube import GOAL,apply
    torch.set_num_threads(2);out=a.out;out.mkdir(exist_ok=True,parents=True)
    with np.load(a.panel or a.drill/'dataset'/'test.npz') as f:z=dict(f)
    b=np.repeat(z['board'],4);g=np.tile(np.arange(4,dtype=np.uint8),len(z['board']));d=z['d'].ravel()
    for k in a.methods:
        scorer=make_scorer(k,a)
        is_deep=a.shallow_gate
        baseline=('sym_classical' if k.startswith('sym_') else 'pattern_classical' if k.startswith('pattern') else 'macro_classical' if k.startswith('macro') else 'classical')
        shallow=make_scorer(baseline,a) if is_deep else None
        paths,queries=rollout(bank,eg,scorer,b,g,24,shallow)
        length=np.array([-1 if p is None else len(p) for p in paths])
        assert np.all((length<0)|(length>=d))
        summary=dict(cases=len(length),solved=int((length>=0).sum()),shortest=int((length==d).sum()),mean_queries=float(queries.mean()),by_grammar=[int((length[g==j]==d[g==j]).sum()) for j in range(4)])
        with writing(out/(k+'.jsonl.gz')) as stream:
            for i,p in enumerate(paths):
                j=i//4; gr=int(g[i])
                scr=INV[z['routes'][j,3,:z['d'][j,3]][::-1]].tolist()
                ref=z['routes'][j,gr,:d[i]].tolist()
                if p is not None:
                    assert all(m%3!=1 or gr&(1<<(m//3)) for m in p)
                    assert np.array_equal(apply(GOAL,scr+p),GOAL)
                word=lambda ms:' '.join(NAMES[m] for m in ms)
                stream.write(json.dumps(dict(board=str(b[i]),grammar=gr,scramble=word(scr),shortest_length=int(d[i]),optimal=word(ref),solution=word(p) if p is not None else None,decisions=int(queries[i])))+'\n')
        (out/(k+'.json')).write_text(json.dumps(summary,indent=2)+'\n')
        np.savez_compressed(out/(k+'.npz'),board=b,grammar=g,length=length,depth=d,decisions=queries)
        print(k,summary,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--drill',type=Path,required=True);p.add_argument('--methods',nargs='+',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--shallow-gate',action='store_true');p.add_argument('--panel',type=Path);p.add_argument('--selector',type=Path);p.add_argument('--depth-controls',type=Path);p.add_argument('--depth-weights',type=Path);p.add_argument('--residual-weights',type=Path);p.add_argument('--sym-weights',type=Path)
    for k in ['pattern','pattern-weights','macro','macro-weights','dual-plugin','dual','dual-weights']:p.add_argument('--'+k,type=Path)
    with threadpool_limits(2):run(p.parse_args())
