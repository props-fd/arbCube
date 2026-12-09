"""Rank legal turns for a two-face cube with a trained six-piece pattern graph."""

from pathlib import Path
import argparse
import ctypes as C
import sys
import json
import numpy as np
import torch
from depth_live import init_policy


def score(scramble, grammar, ckpt, drill):
    sys.path.insert(0, str(drill))
    from prepare import lib, transitions, KEY, UINT

    engine = lib(drill.parent)
    _, roots = transitions(drill.parent)
    from cube import NAMES, parse

    ids = parse(scramble)
    if any(i > 5 for i in ids):
        raise ValueError("The two-face drill accepts U and R turns.")
    key = sum(int(pos) << (5 * j) for j, pos in enumerate(roots))
    engine.next_board.argtypes = [C.c_uint64, C.c_int]
    engine.next_board.restype = C.c_uint64
    for a in ids:
        key = engine.next_board(key, int(a))
    board = np.array([key], "u8")
    group = np.array([grammar], "u1")
    x = np.empty((1, 6, 7, 2), "u1")
    engine.visited_observations.argtypes = [KEY, UINT, C.c_int, UINT]
    engine.visited_observations(board, group, 1, x)
    vals = init_policy(ckpt, size=3)(board, group, x)[0]
    legal = x[0, :, 0, 0] != 255
    order = np.argsort(-vals)
    return {
        "scramble": scramble,
        "rule": grammar,
        "best": NAMES[int(order[0])],
        "ranked": [
            {"move": NAMES[int(a)], "score": float(vals[a])} for a in order if legal[a]
        ],
    }


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scramble")
    p.add_argument("--grammar", type=int, choices=range(4), default=3)
    p.add_argument(
        "--drill", required=True, type=Path, help="Existing restricted_drill directory"
    )
    p.add_argument("--checkpoint", type=Path, default=here / "big_results/graph.pt")
    a = p.parse_args()
    torch.set_num_threads(2)
    print(json.dumps(score(a.scramble, a.grammar, a.checkpoint, a.drill), indent=2))
