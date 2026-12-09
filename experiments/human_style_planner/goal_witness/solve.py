"""Choose a cross color and first pair, solve the scrambled cube, and replay every turn."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits

from candidates import make_summaries

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "goal_choice"), str(ROOT / "pattern_witness")]
from evaluate_choices import full_plan
from goals import states, FRAMES, GOAL, FACES, apply, parse, display, build
from evaluate import lookup
from planner import Oracle
from bank import open_bank, features
from classical_witness import heuristic, raw_bounds
from learner import Ranker


def choose_goal(scramble, method, cache):
    patterns = ROOT / "pattern_witness/results"
    summary = json.loads((patterns / "summary.json").read_text())
    x = features(open_bank(cache), states(scramble))
    if method == "graph":
        ck = torch.load(
            patterns / (summary["selected"]["graph"] + ".pt"),
            map_location="cpu",
            weights_only=True,
        )
        net = Ranker(ck["mode"], ck["width"])
        net.load_state_dict(ck["state"])
        with torch.inference_mode():
            scores = net.eval()(torch.as_tensor(x)).numpy()
    else:
        params = summary["classical"]
        scores = heuristic(raw_bounds(x), params["weight"], params["beta"])
    features_for_goals = make_summaries(x, {method: scores})[method]
    regressor = joblib.load(HERE / "results/calibrators.joblib")[method]
    return int(regressor.predict(features_for_goals).argmin())


def solve(scramble, method, cache):
    if np.array_equal(apply(GOAL, scramble), GOAL):
        slot = 0
        result = dict(
            goal=slot,
            cross="D",
            prefix="",
            solution="",
            turns=0,
            opening_turns=0,
            expanded=0,
            verified=True,
        )
    else:
        slot = choose_goal(scramble, method, cache)
        search_settings = json.loads(
            (ROOT / "cross_transfer/results/summary.json").read_text()
        )
        rank = lookup(search_settings["chosen_classical_tie_weight"])
        oracle = Oracle()
        try:
            result = full_plan(build(), oracle, scramble, slot, None, rank, {})
        finally:
            oracle.close()
    center_faces = GOAL[FRAMES[slot]][4::9]
    front, right = FACES[center_faces[2]], FACES[center_faces[1]]
    return dict(
        scramble=display(scramble),
        method=method,
        pair_edge=front + right,
        pair_corner=result["cross"] + front + right,
        **result,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--solve",
        required=True,
        metavar="SCRAMBLE",
        help="space-separated face turns in standard notation",
    )
    p.add_argument("--method", choices=["graph", "classical"], default="graph")
    p.add_argument(
        "--cache",
        type=Path,
        default=Path(tempfile.gettempdir()) / "xcross-five",
        help="directory for reusable five-piece pattern tables",
    )
    args = p.parse_args()
    try:
        moves = list(parse(args.solve))
    except ValueError as exc:
        p.error(
            f"Invalid scramble ({exc}). Use U, R, F, D, L, B with optional 2 or prime."
        )
    torch.set_num_threads(1)
    with threadpool_limits(limits=1):
        print(json.dumps(solve(moves, args.method, args.cache)))
