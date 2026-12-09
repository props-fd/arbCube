"""Return a complete practice plan under the frozen two-frame objective."""

import argparse
import json
import time
import sys
from pathlib import Path

import torch

from frame_prior import FixedFramePrior, make_frame_rank
from mean_search import open_guide
from cube import GOAL, apply, display, parse
from planner import Oracle, search


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scramble", help="Singmaster face turns, starting white up and green front")
    parser.add_argument("--model", default="cubie", choices=("cubie","ensemble","tree","piece_tree","fixed_prior"))
    parser.add_argument("--short-cross", action="store_true", help="include short openings from the four-edge distance table")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    scramble = parse(args.scramble)
    if (apply(GOAL,scramble)==GOAL).all():
        print(json.dumps(dict(verified=True, moves=[], instructions=[])) if args.json else "Already solved.")
        return
    start = time.perf_counter()
    guide = None if args.model=="fixed_prior" else open_guide(args.model)
    rank, _ = make_frame_rank(FixedFramePrior.load(), policy_weight=0. if guide is None else .5)
    if args.short_cross:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cross_search"))
        from cross_paths import CrossOracle
        oracle = CrossOracle()
    else:
        oracle = Oracle()
    try:
        plan = search(scramble,oracle,guide,beam=3,variants=2,stage_weight=0,rank_branch=rank)
    finally:
        oracle.close()
        if hasattr(guide,"close"):
            guide.close()
    plan.update(htm=len(plan["moves"]),timing_s=time.perf_counter()-start, model=args.model, short_cross=args.short_cross, scramble=args.scramble)
    if args.json:
        print(json.dumps(plan,indent=2))
    else:
        print(f"{plan['htm']} face turns, {len(plan['instructions'])} instructions. Start white up and green front.")
        for n,step in enumerate(plan["instructions"],1):
            print(f"{n:2}. {step['name']:<26} {step['notation']}")
        print(f"Original-frame solution: {display(plan['moves'])}")


if __name__=="__main__":
    main()
