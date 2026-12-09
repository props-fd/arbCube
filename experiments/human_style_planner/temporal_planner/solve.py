"""Print a complete human-style 3x3 plan selected by the longer-history policy."""
import argparse
import json
import time

from full_plans import ROOT, CrossOracle, FixedFramePrior, generate, select, torch
from cube import GOAL, apply, display, parse
from context_policy import ContextPolicy


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scramble", help="Face turns, with white up and green front")
    p.add_argument("--model", default="physical",
                   choices=("physical","rewired","original","ngram","fixed_prior","shortest","tree_counts","tree_context"))
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    start = time.perf_counter()
    moves = list(parse(args.scramble))
    if (apply(GOAL,moves) == GOAL).all():
        print('{"verified":true,"moves":[],"instructions":[]}' if args.json else "Already solved.")
        return
    prior = FixedFramePrior.load()
    oracle = CrossOracle()
    policy = None
    try:
        if args.model not in ("fixed_prior", "shortest"):
            policy = ContextPolicy(ROOT,ROOT/"temporal_policy/results",arm=args.model)
        row = next(generate([dict(id="input",scramble_moves=moves)],oracle,prior))
        picks,_ = select([row], args.model, policy, prior)
        plan = row["candidates"][picks[0]]
    finally:
        oracle.close()
        if hasattr(policy, "close"):
            policy.close()
    seconds = time.perf_counter()-start
    result = dict(model=args.model, scramble_moves=moves, seconds_after_imports=seconds,
                  pool_size=len(row["candidates"]), **plan)
    if args.json:
        print(json.dumps(result,indent=2))
    else:
        print(f"{len(plan['moves'])} turns in {len(plan['instructions'])} instructions.")
        for i,step in enumerate(plan["instructions"],1):
            print(f"{i}. {step['name']}  {step['notation']}")
        print(f"Original-frame moves  {display(plan['moves'])}")


if __name__ == "__main__":
    main()

