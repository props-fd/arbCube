"""Compare graph-selected next pairs with short legal choices on every official benchmark scramble."""
import argparse
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from solve_intent import HERE, Solver


def summary(deltas):
    rng=np.random.default_rng(27603)
    a=np.asarray(deltas)
    q=np.quantile(a[rng.integers(0,len(a),size=(6000,len(a)))].mean(1),[.025,.975])
    return [float(a.mean()),*q.tolist()]


def main(args):
    root=args.root.resolve()
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(1)
    solver=Solver(root,args.weights or root/'pair_intent/results','graph')
    sys.path.insert(0,str(root/'assessment'))
    from trajectory import BOARD,rollout
    starts=[json.loads(line) for line in (root/'data/wca_benchmark.jsonl').read_text().splitlines()]
    assert len({s['id'] for s in starts})==len(starts)==240
    rows=[]
    lengths={m:[] for m in ('graph','shortest_first_pair','shortest_full_candidate')}
    elapsed=[]
    candidates=0
    available=0
    single=0
    try:
        for r in starts:
            clock=perf_counter()
            p=solver.solve(r['scramble_moves'],compare_candidates=True)
            elapsed.append(perf_counter()-clock)
            initial=solver.cube.apply(solver.cube.GOAL,r['scramble_moves'])
            cross_state=solver.cube.apply(initial,p['cross_turns'])
            available+=sum(not v for v in solver.cube.facts(cross_state,p['cross'])[1])
            assert np.array_equal(rollout(r['scramble_moves'],p['moves'])[-1],BOARD.goal_color)
            for q in p['candidates']:
                assert np.array_equal(rollout(r['scramble_moves'],q['full_moves'])[-1],BOARD.goal_color)
            candidates+=len(p['candidates'])
            if not p['candidates']:
                selections={name:p['moves'] for name in lengths}
                single+=1
            else:
                closest=min(p['candidates'],key=lambda a:(len(a['first_macro']),a['first_macro'],a['slot']))
                best=min(p['candidates'],key=lambda a:(len(a['full_moves']),a['full_moves'],a['slot']))
                selections=dict(graph=p['moves'],shortest_first_pair=closest['full_moves'],
                                shortest_full_candidate=best['full_moves'])
            for name,turns in selections.items():
                lengths[name].append(len(turns))
            rows.append(dict(id=r['id'],competition_id=r['competition_id'],**p,
                             length_baselines={k:len(v) for k,v in selections.items()}))
    finally:
        solver.close()
    counts={k:np.asarray(v) for k,v in lengths.items()}
    result=dict(official_scrambles=len(starts),distinct_competitions=len({r['competition_id'] for r in starts}),
        no_pending_pair=single,eligible_targets=available,verified_target_candidates=candidates,
        graph_plans_verified=len(starts),mean_cross_turns=float(np.mean([len(r['cross_turns']) for r in rows])),
        mean_face_turns={k:float(v.mean()) for k,v in counts.items()},
        graph_minus_baseline_turns={k:summary(counts['graph']-v) for k,v in counts.items() if k!='graph'},
        comparison_counts={k:dict(graph_shorter=int((counts['graph']<v).sum()),equal=int((counts['graph']==v).sum()),
                                 graph_longer=int((counts['graph']>v).sum())) for k,v in counts.items() if k!='graph'},
        median_all_candidate_seconds=float(np.median(elapsed)),
        verification='Every candidate and graph path replayed with the independent sticker simulator.',
        comparator='Shortest first macro breaks ties lexicographically on the macro then target index. The shortest full candidate is a hindsight length bound within the same candidate pool.',
        domain='Official benchmark scrambles do not have a human pair label. This evaluates legal standalone solves and turn count.')
    with gzip.open(args.out/'standalone_plans.jsonl.gz','wt') as f:
        for r in rows:
            f.write(json.dumps(r,separators=(',',':'))+'\n')
    (args.out/'standalone_summary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE.parent)
    p.add_argument('--out',type=Path,default=HERE/'results')
    p.add_argument('--weights',type=Path,help='Directory containing both trained graph seeds.')
    main(p.parse_args())
