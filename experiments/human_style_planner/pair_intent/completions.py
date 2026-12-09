"""Replay human cross prefixes, choose one next F2L pair, and complete the rest of the cube."""
import argparse
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
ARMS=('graph','flat','boosted','distance')


def digest(s):
    return sha256(s.encode()).digest()


def select_cases(rows, meta, n):
    eligible=np.flatnonzero(meta['observed']==0)
    order=sorted(eligible,key=lambda i:(int(meta['stage'][i]),digest(
        'pair-continuation-v1|'+str(meta['id'][i])+'|'+str(meta['stage'][i]))))
    seen=set()
    selected=[]
    for i in order:
        key=rows[meta['id'][i]]['symmetry_key']
        if key in seen:
            continue
        seen.add(key)
        selected.append(i)
        if len(selected)==n:
            break
    if len(selected)!=n:
        raise ValueError('Insufficient distinct eligible test-scramble classes.')
    return selected


def targets(before,after,cross,cube):
    l=cube.facts(before,cross)
    r=cube.facts(after,cross)
    if not l[0] or not r[0] or any(a and not b for a,b in zip(l[1],r[1])):
        return []
    return [i for i,(a,b) in enumerate(zip(l[1],r[1])) if b and not a]


def moves_from(offers):
    return sorted({tuple(p['moves']) for p in offers},key=lambda path:(len(path),path))


def legal_pairs(start,path,cross,oracle,cube,planner):
    offers=oracle.many([dict(kind='pair',cross=cross,path=path,width=2)])[0]
    choices={}
    for moves in moves_from(offers):
        end=cube.apply(start,moves)
        changed=targets(start,end,cross,cube)
        if len(changed)!=1 or changed[0] in choices:
            continue
        stage=planner.build_stage('pair',start,end,cross,moves)
        assert stage is not None
        choices[changed[0]]=planner.Branch(cross,end,moves,[stage])
    return choices


def finish(start,path,branches,oracle,cube,planner):
    for kind in ['pair']*3+['oll','pll']:
        active=[i for i,b in branches.items() if not planner.skipped(kind,b)]
        if not active:
            continue
        queries=[dict(kind=kind,cross=branches[i].cross,path=path+list(branches[i].moves),width=2) for i in active]
        for i,offers in zip(active,oracle.many(queries)):
            b=branches[i]
            for moves in moves_from(offers):
                end=cube.apply(b.state,moves)
                stage=planner.build_stage(kind,b.state,end,b.cross,moves)
                if stage is not None:
                    branches[i]=planner.Branch(b.cross,end,b.moves+moves,b.stages+[stage])
                    break
            else:
                raise RuntimeError(f'Could not complete {kind} after pair {i}')
    out={}
    for i,b in branches.items():
        assert np.array_equal(b.state,cube.GOAL)
        out[i]=dict(generated_suffix=list(b.moves),first_macro=list(b.stages[0]['moves']),
                    instructions=planner.compile_plan(b,start))
    return out


def top_group(scores,legal):
    high=max(scores[i] for i in legal)
    return sorted(i for i in legal if scores[i]==high)


def make_row(i,meta,hum,oracle,imports):
    from dataset import fixed
    cube,planner,cg,canonical=imports
    h=hum[meta['id'][i]]
    ident=h['id']
    assert h['split_id']==2
    stage=int(meta['stage'][i])
    now=int(meta['now'][i])
    assert now==h['stages'].index(stage)
    cross=str(meta['cross'][i])
    scramble=h['scramble_moves']
    assert all(m<18 for m in scramble)
    prefix=h['actions'][:now]
    human=canonical(prefix)
    start=cube.apply(cube.GOAL,scramble)
    at=cube.apply(start,human)
    np.testing.assert_array_equal(at,fixed(cg.apply(cg.apply(cg.GOAL,scramble),prefix)))
    complete,solved,_,_=cube.facts(at,cross)
    assert complete and np.array_equal(~np.asarray(solved),meta['available'][i])
    path=scramble+human
    branches=legal_pairs(at,path,cross,oracle,cube,planner)
    if not branches:
        raise RuntimeError('The common generator produced no valid single-target insertion.')
    options=sorted(branches)
    allowed=list(np.flatnonzero(meta['available'][i]).astype(int))
    assert set(options)<=set(allowed)
    completed=finish(at,path,branches,oracle,cube,planner)
    # Independently verify the full generated path and its first single-pair boundary for every legal target.
    for target,p in completed.items():
        assert np.array_equal(cube.apply(start,human+p['generated_suffix']),cube.GOAL)
        assert targets(at,cube.apply(at,p['first_macro']),cross,cube)==[target]
    methods={}
    for method in ARMS:
        scores=meta[method][i].astype(float)
        tie=lambda t:digest('pair-distance-tie-v1|'+ident+'|'+str(t))
        ordered=sorted(allowed,key=lambda j:(-scores[j],tie(j)))
        offered=[j for j in ordered if j in options]
        preferred=int(ordered[0])
        chosen=int(offered[0])
        methods[method]=dict(scores=scores.tolist(),preference=preferred,target=chosen,
             target_name=cube.pairname(chosen,cross),tied_after_generation=list(map(int,top_group(scores,options))),
             tied_before_generation=list(map(int,top_group(scores,allowed))),fallback=preferred!=chosen,
             full_turns=len(human)+len(completed[chosen]['generated_suffix']),
             generated_turns=len(completed[chosen]['generated_suffix']))
    return dict(id=ident,athlete=h['athlete'],symmetry_key=h['symmetry_key'],stage=stage,cross=cross,
                human_target=int(meta['label'][i]),scramble=scramble,scramble_notation=cube.display(scramble),
                recorded_prefix_actions=prefix,human_prefix=human,human_prefix_notation=cube.display(human),
                eligible_pairs=list(map(int,allowed)),offered_pairs=options,
                continuations={j:{**p,'suffix_notation':cube.display(p['generated_suffix'])} for j,p in completed.items()},
                methods=methods)


def summary(rows,cluster):
    actors=np.array([r['athlete'] for r in rows])
    counts=Counter(actors)
    largest=counts.most_common(1)[0]
    points={}
    details={}
    for arm in ARMS:
        picked=[r['methods'][arm] for r in rows]
        hit=np.asarray([p['target']==r['human_target'] for p,r in zip(picked,rows)],float)
        points[arm]=hit
        coverage=np.asarray([r['human_target'] in r['offered_pairs'] for r in rows])
        expected=np.asarray([float(r['human_target'] in p['tied_after_generation'])/len(p['tied_after_generation'])
                             for r,p in zip(rows,picked)])
        details[arm]=dict(full_verified_solves=len(rows),matched_human_next_pair=int(hit.sum()),agreement=cluster(hit,actors),
            agreement_on_offered_labels=float(hit[coverage].mean()),uniform_top_tie_agreement=float(expected.mean()),
            mean_generated_turns=float(np.mean([p['generated_turns'] for p in picked])),
            mean_full_turns_including_human_prefix=float(np.mean([p['full_turns'] for p in picked])),
            preferred_target_unavailable=sum(p['fallback'] for p in picked),
            ambiguous_top_score_count=sum(len(p['tied_after_generation'])>1 for p in picked),
            equal_athlete_weight=float(np.mean([hit[actors==a].mean() for a in counts])),
            exclude_largest_athlete=float(hit[actors!=largest[0]].mean()))
    return dict(selection='Earliest annotated stage first, then SHA-256 of pair-continuation-v1|solve-id|stage; one per test scramble symmetry class; no model scores or labels examined.',
                ties='All methods break exact top-score ties by SHA-256(pair-distance-tie-v1|solve-id|target index). Uniform expectation is reported separately.',
                split='test',starts=len(rows),stage_counts=dict(Counter(r['stage'] for r in rows)),athletes=len(counts),
                largest_athlete_starts=largest[1],total_offered_pairs=sum(len(r['offered_pairs']) for r in rows),
                total_eligible_pairs=sum(len(r['eligible_pairs']) for r in rows),
                human_target_offered=sum(r['human_target'] in r['offered_pairs'] for r in rows),
                mean_human_prefix_turns=float(np.mean([len(r['human_prefix']) for r in rows])),
                models=details,graph_minus={k:cluster(points['graph']-points[k],actors) for k in ARMS if k!='graph'})


def main(args):
    root=args.root.resolve()
    sys.path[:0]=[str(root/'pair_intent'),str(root/'solver'),str(root/'assessment'),str(root)]
    from data import cube_graph as cg
    import cube,planner
    from human_judge import canonical
    from evaluate import cluster
    if args.decisions is None:
        args.decisions=root/'pair_intent/results/decisions.npz'
    with gzip.open(root/'data/human_trajectories.jsonl.gz','rt') as f:
        hum={r['id']:r for r in map(json.loads,f) if r['split_id']==2}
    with np.load(args.decisions) as f:
        meta={k:f[k] for k in f.files}
    if args.neural_predictions:
        for method in ('graph','flat'):
            probs=np.mean([np.load(args.neural_predictions/f'{method}_{s}.npy') for s in (51,224)],axis=0)
            if probs.shape!=meta[method].shape:
                raise ValueError(f'Unmatched probabilities for {method}')
            meta[method]=probs
    cases=select_cases(hum,meta,args.count)
    args.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    oracle=planner.Oracle()
    try:
        for j,i in enumerate(cases):
            rows.append(make_row(i,meta,hum,oracle,(cube,planner,cg,canonical)))
            if (j+1)%60==0:
                print('Verified full candidate sets',j+1,flush=True)
    finally:
        oracle.close()
    result=summary(rows,cluster)
    with (args.out/'pair_plans.jsonl').open('w') as f:
        for row in rows:
            f.write(json.dumps(row,separators=(',',':'))+'\n')
    (args.out/'pair_plans_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE.parent)
    p.add_argument('--decisions',type=Path)
    p.add_argument('--neural-predictions',type=Path,help='Use alternate GNN and flat probabilities in the same test-row order.')
    p.add_argument('--out',type=Path,default=HERE/'results')
    p.add_argument('--count',type=int,default=240)
    main(p.parse_args())
