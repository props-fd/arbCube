"""Solve a scramble or a standalone sticker string and print every turn in order."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from puzzle import (
    DEFAULT_ARCHIVE,
    HERE,
    color_string,
    decode_move,
    encode_move,
    load_engine,
    replay,
)
from search import Policies, beam, perimeter


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    ap.add_argument("--dimension", choices=(3, 4, 5), type=int, required=True)
    inputs = ap.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--scramble", help="signed-axis tokens from the solved cube, separated by spaces"
    )
    inputs.add_argument(
        "--state", help="sticker string in the archive lexicographic position order"
    )
    ap.add_argument("--method", choices=("gnn", "patch", "constructive", "auto"), default="auto")
    ap.add_argument(
        "--max-moves",
        type=int,
        default=12,
        help="neural search cap, including any exact finishing moves",
    )
    ap.add_argument(
        "--finish-turns",
        type=int,
        choices=(0, 2),
        default=0,
        help="use an optional exact two-turn finishing table",
    )
    args = ap.parse_args()
    if args.max_moves < 0:
        ap.error("--max-moves must be nonnegative")
    torch.set_num_threads(1)
    Cube = load_engine(args.archive)
    cube = Cube("3" * args.dimension)
    if args.state is not None:
        palette = "aAbBcCdDeE"[: 2 * cube.d]
        if len(args.state) != len(cube.pos) or any(c not in palette for c in args.state):
            ap.error("wrong state size or color alphabet")
        state = np.array([palette.index(c) for c in args.state], dtype=np.uint8)
        if not np.array_equal(np.bincount(state, minlength=2 * cube.d), np.bincount(cube.solved)):
            ap.error("invalid color counts")
    else:
        try:
            ids = [decode_move(w, cube) for w in args.scramble.split()]
        except ValueError as e:
            ap.error(f"invalid move: {e}")
        state = replay(cube, cube.solved, ids)
    path = None
    if args.method != "constructive":
        tails = (
            perimeter(cube) if args.finish_turns else {cube.solved.astype(np.uint8).tobytes(): ()}
        )
        methods = ["gnn", "patch"] if args.method == "auto" else [args.method]
        for mode in methods:
            if mode == "gnn":
                policy = Policies(cube, args.archive)
                method = "Archived 3D-trained GNN"
            else:
                sys.path.insert(0, str(HERE.parent / "patches"))
                from patch import MovePatches, PatchNet, PatchPolicy

                model = PatchNet()
                model.load_state_dict(
                    torch.load(
                        HERE.parent / "patches/results/source_0.pt",
                        weights_only=True,
                        map_location="cpu",
                    )
                )
                policy = PatchPolicy(model.eval(), MovePatches(cube), True)
                method = "3D-trained active-axis patch GNN (seed 0)"
            plain, hybrid, _ = beam(cube, state, policy, "gnn", tails, args.max_moves)
            found = hybrid if args.finish_turns else plain
            if found is not None:
                path, _, suffix = found
                break
    if path is None and args.method in ("constructive", "auto"):
        cache = HERE.parent / "constructive/cache"
        if not (cache / "Solver.class").is_file():
            ap.error(
                "constructive solver needed: run python experiments/dimension_transfer/constructive/setup.py"
            )
        r = subprocess.run(
            ["java", "-Xmx768m", "-cp", str(cache), "Solver"],
            input=color_string(state) + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
        path = [decode_move(w, cube) for w in r.stdout.split()]
        method = "Hatch constructive solver"
        suffix = None
    if path is None:
        print(json.dumps({"solved": False, "reason": "neural search budget exhausted"}))
        return
    if not np.array_equal(replay(cube, state, path), cube.solved):
        raise AssertionError("invalid solution")
    print(
        json.dumps(
            {
                "dimension": cube.d,
                "start": color_string(state),
                "method": method,
                "solved": True,
                "length": len(path),
                "exact_suffix_turns": suffix,
                "solution": " ".join(encode_move(cube.moves[i]) for i in path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
