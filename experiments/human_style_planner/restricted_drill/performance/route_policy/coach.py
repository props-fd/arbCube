"""Return the complete move-tree rollout for one upper/right-face scramble."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch


def solve(scramble, grammar, drill, weights):
    macro = drill / "performance" / "macro"
    sys.path[:0] = [str(macro), str(drill / "performance" / "solutions"), str(drill)]
    from features import extractor
    from hybrid_plan import bridge
    from rollout import rollout
    from runtime import inference_bank
    from solve import allowed, GRAMMARS, NAMES, parse_scramble
    from train_macro import MacroNet

    raw = parse_scramble(scramble)
    rule = GRAMMARS[grammar]
    bank, home = inference_bank(drill)
    from cube import apply, GOAL

    board = home
    for move in raw:
        board = bank.next_board(board, move)
    torch.set_num_threads(2)
    checkpoint = torch.load(weights, weights_only=True, map_location="cpu")
    model = MacroNet(checkpoint["kind"], checkpoint["width"])
    model.load_state_dict(checkpoint["state"])
    model.eval()
    features = extractor(drill)

    def rank(boards, rules, unused):
        with torch.inference_mode():
            inputs = torch.from_numpy(features(boards, rules))
            return model(inputs, torch.from_numpy(rules.astype("i8")))[0].numpy()

    paths, counts = rollout(
        bank,
        bridge(bank, home, 4),
        rank,
        np.array([board], dtype="u8"),
        np.array([rule], dtype="u1"),
        24,
    )
    route = paths[0]
    if route is not None:
        solved = np.array_equal(apply(apply(GOAL, raw), route), GOAL)
        if not solved or not all(allowed(rule, m) for m in route):
            raise ValueError("Returned route failed verification")
    return {
        "scramble": scramble,
        "grammar": grammar,
        "policy_decisions": int(counts[0]),
        "verified_solve": route is not None,
        "solution": None if route is None else " ".join(NAMES[m] for m in route),
        "commands": None if route is None else len(route),
    }


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scramble")
    parser.add_argument(
        "--grammar", choices=["quarter", "u-half", "r-half", "both"], default="both"
    )
    parser.add_argument("--drill", type=Path, default=here.parent.parent)
    parser.add_argument("--weights", type=Path, default=here / "weights/graph.pt")
    args = parser.parse_args()
    print(
        json.dumps(
            solve(args.scramble, args.grammar, args.drill.resolve(), args.weights),
            indent=2,
        )
    )
