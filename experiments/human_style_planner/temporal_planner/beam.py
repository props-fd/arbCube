"""Run the longer-history policy inside the legal stage beam and verify its winning path."""
import argparse
import json
import time

import numpy as np
from full_plans import (ROOT, HERE, CrossOracle, FixedFramePrior, make_frame_rank, jsonlines, events,
                        verify, torch, search, load, score, canonical, Path)
from cube import GOAL, apply, parse, display
from context_policy import ContextPolicy


class ContextGuide:
    history_length = 10

    def __init__(self, model):
        self.model = model
        self.cache = {}

    def assess(self, walks):
        missing = {}
        trails = []
        for states, actions, _, previous, _ in walks:
            trail = []
            for state, action in zip(states, actions):
                key = (state.tobytes(), previous)
                if key not in self.cache:
                    missing.setdefault(key, (state, previous))
                trail.append((key, action))
                previous = (*previous[1:], action)
            trails.append(trail)
        if missing:
            boards, history = zip(*missing.values())
            estimates = self.model.predict(np.stack(boards), np.asarray(history))
            self.cache.update((k, -p) for k,p in zip(missing, estimates))
        return [(sum(float(self.cache[key][move]) for key,move in trail), 0., 0.) for trail in trails]


def generate(scramble, oracle, guide, prior):
    rank, _ = make_frame_rank(prior, policy_weight=.5 if guide else 0.)
    if guide:
        guide.cache.clear()
    started = time.perf_counter()
    plan = search(scramble,oracle,guide,beam=3,variants=2,stage_weight=0,rank_branch=rank)
    duration = time.perf_counter()-started
    verify(scramble, plan)
    if guide:
        row = dict(scramble_moves=scramble)
        states,hist,actions = events(row, plan)
        logp = guide.model.predict(states,hist)
        total = -logp[np.arange(len(actions)),actions].sum(dtype=float)
        if not np.isclose(total,plan["nll"],rtol=1e-5,atol=2e-4):
            raise ValueError("Winning beam score disagrees with direct full-history replay")
    return plan, duration


def main():
    p = argparse.ArgumentParser(description=__doc__)
    target = p.add_mutually_exclusive_group(required=True)
    target.add_argument("--manifest", type=Path)
    target.add_argument("--scramble", help="Face turns, initially white up and green front")
    p.add_argument("--out", type=Path)
    p.add_argument("--assets", type=Path, default=ROOT/"temporal_policy/results")
    p.add_argument("--model", default="physical", choices=("physical","original","rewired","fixed_prior","ngram","tree_counts","tree_context","effects_physical","effects_tree","partners","false_partners","partner_base"))
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    if args.manifest and not args.out:
        p.error("--manifest requires --out")
    torch.set_num_threads(1)
    cases = jsonlines(args.manifest) if args.manifest else [dict(id="input",scramble_moves=list(parse(args.scramble)))]
    if not args.manifest and np.array_equal(apply(GOAL,cases[0]["scramble_moves"]), GOAL):
        print('{"verified":true,"moves":[],"instructions":[]}' if args.json else "Already solved.")
        return
    oracle = CrossOracle()
    guide = None
    file = None
    try:
        prior = FixedFramePrior.load()
        if args.model in ("partners","false_partners","partner_base"):
            import sys
            sys.path.insert(0, str(ROOT/"partner_graph"))
            from dynamic_policy import DynamicPolicy
            arms = {"partners":"physical", "false_partners":"false_partners", "partner_base":"original"}
            guide = ContextGuide(DynamicPolicy(ROOT, ROOT/"partner_graph/results", arms[args.model]))
        elif args.model.startswith("effects_"):
            import sys
            sys.path.insert(0, str(ROOT/"action_effect"))
            from afterstate import AfterstatePolicy
            arm = "physical" if args.model == "effects_physical" else "tree_context"
            guide = ContextGuide(AfterstatePolicy(ROOT, ROOT/"temporal_policy", args.assets,
                                                   ROOT/"action_effect/results", arm=arm))
        elif args.model != "fixed_prior":
            guide = ContextGuide(ContextPolicy(ROOT,args.assets,arm=args.model))
        oracle.many([])
        if args.out:
            args.out.parent.mkdir(parents=True,exist_ok=True)
            tmp = args.out.with_suffix(".partial")
            file = tmp.open("w")
        for row in cases:
            plan, duration = generate(row["scramble_moves"], oracle, guide, prior)
            rec = dict(id=row["id"],scramble_moves=row["scramble_moves"],method=args.model,timing_s=duration,**plan)
            if file:
                file.write(json.dumps(rec,separators=(",",":"))+"\n")
            elif args.json:
                print(json.dumps(rec,indent=2))
            else:
                print(f"{len(plan['moves'])} turns in {len(plan['instructions'])} instructions.")
                for i,step in enumerate(plan["instructions"],1):
                    print(f"{i}. {step['name']}  {step['notation']}")
                print(f"Original-frame moves  {display(plan['moves'])}")
        if file:
            file.close()
            tmp.replace(args.out)
    finally:
        if file:
            file.close()
        oracle.close()
        if guide and hasattr(guide.model, "close"):
            guide.model.close()


if __name__ == "__main__":
    main()

