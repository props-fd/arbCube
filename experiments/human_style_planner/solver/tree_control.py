"""Test the three-head boosted-tree predictor in the same physical CFOP macro beam."""

import argparse
import json
from pathlib import Path
import sys
import time

import torch

from benchmark import load_rows, result
from cube import GOAL, display
from planner import Oracle, PolicyScore, search

HERE = Path(__file__).resolve().parent


class BoostedScore(PolicyScore):
    """Reuse the neural benchmark's exact state/history batching and scoring contract."""

    def __init__(self, family="sticker"):
        super().__init__()
        sys.path.insert(0, str(HERE.parent / "model"))
        from boosted_policy import load_boosted_policy

        self.history = True
        self.model = load_boosted_policy(family=family)
        self.predict = lambda states, histories, model: model.predict(states, histories)

    def close(self):
        self.model.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--beta", type=float, default=8.0)
    parser.add_argument("--stage-weight", type=float, default=2.0)
    parser.add_argument("--label", default="boosted")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument(
        "--grid", action="store_true", help="test four settings on development starts"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    grid = (
        [(beta, gamma) for beta in (2.0, 8.0) for gamma in (0.0, 2.0)]
        if args.grid
        else [(args.beta, args.stage_weight)]
    )
    guide = BoostedScore()
    oracle = Oracle()
    try:
        guide.add([GOAL])
        oracle.many([])
        cases = load_rows(args.dataset)[args.offset :][: args.limit]
        with args.output.open("w") as stream:
            for case in cases:
                scramble = case["scramble_moves"]
                base = {
                    key: case[key]
                    for key in ("id", "competition_id", "scramble_moves", "solver")
                    if key in case
                }
                base["scramble"] = display(scramble)
                for beta, gamma in grid:
                    guide.cache.clear()
                    then = time.perf_counter()
                    path = search(
                        scramble,
                        oracle,
                        guide,
                        beta=beta,
                        weight=0.2,
                        beam=3,
                        variants=2,
                        stage_weight=gamma,
                    )
                    label = f"boosted@{beta:g}~{gamma:g}" if args.grid else args.label
                    row = result(base, label, path, then, beta=beta)
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
                stream.flush()
    finally:
        oracle.close()
        guide.close()


if __name__ == "__main__":
    main()
