"""Recommend a complete opening greedily, then return every face turn to solved."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from rollout import (HERE, choices, build, open_bank, from_moves, run_greedy, complete,
                     parse, display, Oracle, PolicyScore, search, GOAL, apply)


def run(args):
    moves=list(parse(args.scramble))
    device="cpu"
    torch.set_num_threads(1)
    if np.array_equal(apply(GOAL,moves),GOAL):
        return dict(scramble=args.scramble,greedy_opening="",full_solution="",turns=0,
                    instructions=[],used_fallback=False,verified=True)
    name=args.method
    scorers=choices(args.out,[name],device)
    engine=build();bank=open_bank(args.cache) if name.startswith("five_") else None
    path,done=run_greedy(engine,bank,name,scorers[name],from_moves(moves)[None],16)
    prefix=tuple(int(v) for v in path[0] if v>=0)
    oracle=Oracle()
    try:
        if done[0]:
            record=complete(moves,prefix,oracle)
        else:
            plan=search(tuple(moves),oracle,PolicyScore(),rule=True,beam=1,variants=1,fixed_cross="D")
            record=dict(full_solution=display(plan["moves"]),instructions=plan["instructions"],
                        turns=len(plan["moves"]),verified=True)
    finally:oracle.close()
    assert np.array_equal(apply(GOAL,moves+list(parse(record["full_solution"]))),GOAL)
    return dict(scramble=args.scramble,greedy_attempt=display(prefix),used_fallback=not bool(done[0]),**record)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scramble",required=True)
    p.add_argument("--method",default="leaf_graph")
    p.add_argument("--cache",type=Path,default=Path("/tmp/xcross-five"))
    p.add_argument("--out",type=Path,default=HERE/"results")
    with threadpool_limits(limits=1):print(json.dumps(run(p.parse_args())))
