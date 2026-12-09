"""Generate a complete CFOP plan for a fixed-frame scramble."""

import argparse
import json
from pathlib import Path
import time
import torch
from cube import GOAL, apply, parse
from planner import Oracle, PolicyScore, search

COLORS = {
    "U": "white",
    "R": "red",
    "F": "green",
    "D": "yellow",
    "L": "orange",
    "B": "blue",
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scramble", help="space-separated Singmaster face turns")
    p.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "model"
        / "checkpoints"
        / "history_graph.pt",
    )
    p.add_argument("--method", choices=("guided", "rule", "length"), default="guided")
    p.add_argument("--beta", type=float, default=8.0)
    p.add_argument(
        "--stage-weight",
        type=float,
        default=None,
        help="defaults to 2 for the history checkpoint and 0 for state-only checkpoints",
    )
    p.add_argument("--beam", type=int, default=3)
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    scramble = parse(args.scramble)
    if np_solved(scramble):
        print(
            json.dumps({"verified": True, "moves": [], "instructions": []})
            if args.json
            else "Already solved."
        )
        return
    start = time.perf_counter()
    policy = PolicyScore(args.model) if args.method == "guided" else None
    oracle = Oracle()
    gamma = (
        args.stage_weight
        if args.stage_weight is not None
        else (2.0 if policy and policy.history else 0.0)
    )
    try:
        out = search(
            scramble,
            oracle,
            policy,
            beta=args.beta,
            beam=args.beam,
            rule=args.method == "rule",
            stage_weight=gamma,
        )
    finally:
        oracle.close()
    out.update(
        scramble=args.scramble,
        method=args.method,
        beta=args.beta,
        stage_weight=gamma,
        start_facelets="".join("URFDLB"[i] for i in apply(GOAL, scramble)),
        htm=len(out["moves"]),
        timing_s=time.perf_counter() - start,
    )
    if args.json:
        print(json.dumps(out, indent=2))
        return
    print(
        f"{out['htm']} face turns, {len(out['instructions'])} instructions. Start white up, green front."
    )
    print(
        f"Cross color is {COLORS[out['cross']]}. Turns below follow the hold shown. Pair labels refer to starting face colors."
    )
    for i, step in enumerate(out["instructions"], 1):
        print(f"{i:2}. {step['name']:<23}  {step['notation']}")


def np_solved(scramble):
    return (apply(GOAL, scramble) == GOAL).all()


if __name__ == "__main__":
    main()
