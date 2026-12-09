"""Solve a two-face cube scramble with a learned policy from both ends and verify every sticker."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
NAMES=("U","U2","U'","R","R2","R'")
GRAMMAR={"quarter":0,"u-half":1,"r-half":2,"both":3}
INVERSE=np.asarray([2,1,0,5,4,3])
MODELS=("graph","shared","rewired","wide-graph","wide-shared","wide-rewired","wide-boost","boost","hand","hand-four-piece")

def solve(args):
    sys.path.insert(0,str(args.drill.resolve()))
    sys.path.insert(0,str(args.mixed.resolve()))
    from solve import parse_scramble
    from runtime import inference_bank as bank_for
    from hybrid_plan import bridge
    from rollout import rollout
    raw=parse_scramble(args.scramble)
    rule=GRAMMAR[args.grammar]
    feasible=tuple(NAMES[i] for i in range(6) if i%3!=1 or rule&(1<<(i//3)))
    from prepare import transitions
    transitions(args.drill.parent)
    from cube import GOAL,apply
    initial=apply(GOAL,raw)
    report={'scramble':args.scramble,'grammar':args.grammar,'legal_commands':feasible,'policy':args.model,
            'method':'two-ended greedy','max_commands':24}
    def text(route):return ' '.join(NAMES[i] for i in route)
    if np.array_equal(initial,GOAL):
        return dict(report,solved=True,solution='',commands=0,forward_decisions=0,inverse_decisions=0,
                    chosen='already solved',verified_all_54_stickers=True)
    bank,home=bank_for(args.drill)
    goals=bridge(bank,home,4)
    if args.model in ('hand','hand-four-piece'):
        from classical_live import init_symmetry_ceiling
        scorer=init_symmetry_ceiling(3 if args.model=='hand' else 2)
    else:
        from depth_live import init_policy
        if args.model in ('boost','wide-boost'):
            controls=args.controls or (HERE.parent/'evaluation'/'scaled_controls' if args.model=='wide-boost' else args.mixed/'big_controls')
            scorer=init_policy(kind='boost',controls=controls,size=3)
        else:
            weights=args.weights
            if weights is None:
                weights=(HERE.parent/'cloud'/'vertex_wide'/'result'/'wide_large'/(args.model[5:]+'.pt') if args.model.startswith('wide-') else args.mixed/'big_results'/(args.model+'.pt'))
            scorer=init_policy(weights,size=3)
    b=home
    for m in raw:b=bank.next_board(b,m)
    rev=home
    for m in INVERSE[np.asarray(raw,dtype=int)[::-1]]:rev=bank.next_board(rev,int(m))
    sols,counts=rollout(bank,goals,scorer,np.array([b,rev],np.uint64),np.array([rule,rule],np.uint8),24)
    candidates=[]
    for k,p in enumerate(sols):
        if p is None:continue
        path=p if k==0 else INVERSE[np.asarray(p,dtype=int)[::-1]].tolist()
        if any(NAMES[m] not in feasible for m in path) or not np.array_equal(apply(initial,path),GOAL):
            raise RuntimeError('A candidate failed the independent 54-sticker replay.')
        candidates.append((len(path),k,path))
    report.update(forward_decisions=int(counts[0]),inverse_decisions=int(counts[1]),
                  branches_solved=len(candidates))
    if not candidates:return dict(report,solved=False,solution=None,commands=None,
                                   status='Both attempts exhausted their move budget or repeated a board.')
    length,idx,moves=min(candidates)
    return dict(report,solved=True,solution=text(moves),commands=length,
                chosen='inverse' if idx else 'forward',verified_all_54_stickers=True)

def parse():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('scramble',help="Space-separated U and R turns, for example R U2 R'.")
    ap.add_argument('--grammar',choices=GRAMMAR,default='both');ap.add_argument('--model',choices=MODELS,default='wide-graph')
    ap.add_argument('--drill',type=Path,default=HERE.parent.parent);ap.add_argument('--mixed',type=Path,default=HERE.parent/'mixed')
    ap.add_argument('--weights',type=Path,help='Override the archived six-piece checkpoint.')
    ap.add_argument('--controls',type=Path,help='Override the six-piece fitted boosted-tree directory.')
    return ap.parse_args()
if __name__=='__main__':
    args=parse();torch.set_num_threads(2)
    try:result=solve(args)
    except (FileNotFoundError,ValueError) as exc:
        print(str(exc),file=sys.stderr);sys.exit(2)
    print(json.dumps(result,indent=2))
    if not result['solved']:sys.exit(1)
