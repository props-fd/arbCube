"""Solve a complete 4D puzzle with fitted graph messages or a classical ordering."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "bonds"))
from train import engine
from compact import CompactSearch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=HERE.parents[1])
    ins = p.add_mutually_exclusive_group(required=True)
    ins.add_argument("--state", help="216 sticker colors in arbCube order")
    ins.add_argument("--scramble", help="space-separated signed turn tokens")
    p.add_argument("--method", choices=("3d", "4d", "classical"), default="3d")
    p.add_argument("--search", choices=("beam", "optimal"), default="beam")
    p.add_argument("--max-moves", type=int, default=14)
    p.add_argument("--cpu-ms", type=float, default=250, help="beam search CPU allowance")
    a = p.parse_args()
    if a.max_moves < 0 or a.cpu_ms <= 0:
        p.error("supply a nonnegative move cap and positive CPU allowance")
    cube = engine(a.repo.resolve())("3333")
    from puzzle import color_string, decode_move, encode_move, replay

    torch.set_num_threads(1)
    if a.state is None:
        try:
            scramble = [decode_move(t, cube) for t in a.scramble.split()]
        except ValueError as err:
            p.error(f"invalid scramble: {err}")
        state = replay(cube, cube.solved, scramble).astype("uint8")
    else:
        palette = "aAbBcCdD"
        if len(a.state) != len(cube.pos) or any(t not in palette for t in a.state):
            p.error("expected 216 sticker colors from aAbBcCdD")
        state = np.array([palette.index(t) for t in a.state], dtype="uint8")
        if not np.array_equal(np.bincount(state, minlength=8), np.bincount(cube.solved)):
            p.error("invalid color counts")
    model = {"3d": "3d_compact1", "4d": "4d_compact1", "classical": "local"}[a.method]
    planner = CompactSearch(cube)
    if a.search == "beam":
        word, _, _ = planner.solve(
            state,
            (model, 32, 2.0 if a.method == "classical" else 0.7),
            a.max_moves,
            a.cpu_ms / 1000,
        )
    else:
        from solver import solve

        def guide(s):
            if a.method == "classical":
                return planner.fast.describe(s[None], False)[0] @ planner.cost["rigid"]
            return planner.native_score(s[None], model)[0]

        try:
            result = solve(
                cube,
                planner.p,
                planner.goal,
                guide,
                state,
                ("square", 1, "all"),
                a.max_moves,
                3,
                True,
                planner.pair,
            )
            word = result["ids"]
        except RuntimeError as err:
            if str(err) != "upper search bound exceeded":
                raise
            word = None
    if word is not None and not np.array_equal(replay(cube, state, word), cube.solved):
        raise AssertionError("replay failed")
    print(
        json.dumps(
            dict(
                dimension=4,
                method=a.method,
                search=a.search,
                start=color_string(state),
                solved=word is not None,
                length=None if word is None else len(word),
                solution=None
                if word is None
                else " ".join(encode_move(cube.moves[i]) for i in word),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
