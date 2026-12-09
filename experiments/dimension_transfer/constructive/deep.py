"""Use only sticker strings with Hatch's constructive solver; cross-check in arbCube."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "solutions"))
from puzzle import (
    DEFAULT_ARCHIVE,
    color_string,
    decode_move,
    encode_move,
    load_engine,
    replay,
    sample,
    witnesses,
)

SOURCE_SHA = "cf725edeb4e67e8d736fdc7322e77c893400fbd4d9453fb9bf15adc32fd551c9"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    ap.add_argument("--count", type=int, default=8)
    args = ap.parse_args()
    cube_type = load_engine(args.archive)
    cache = HERE / "cache"
    if hashlib.sha256((cache / "MagicCubeNdSolve.java").read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("unexpected Java solver source")
    subprocess.run(
        [
            "javac",
            "-encoding",
            "UTF-8",
            "-d",
            str(cache),
            str(cache / "MagicCubeNdSolve.java"),
            str(HERE / "Solver.java"),
        ],
        check=True,
    )
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    with (out / "deep_paths.jsonl").open("w") as f:
        for d in (3, 4, 5):
            cube = cube_type("3" * d)
            for depth in (20, 80):
                cases = list(sample(cube, depth, args.count, 731905))
                puzzle_input = "".join(color_string(s) + "\n" for s, _ in cases)
                runs = subprocess.run(
                    ["java", "-Xmx768m", "-cp", str(cache), "Solver"],
                    input=puzzle_input,
                    text=True,
                    capture_output=True,
                    check=True,
                )
                paths = runs.stdout.splitlines()
                if len(paths) != len(cases):
                    raise AssertionError(runs.stdout[:300])
                lengths = []
                for (s, scramble), words in zip(cases, paths):
                    moves = [decode_move(t, cube) for t in words.split()]
                    if not np.array_equal(
                        replay(cube, cube.solved, scramble), s
                    ) or not cube.is_solved(replay(cube, s, moves)):
                        raise AssertionError((d, depth, "replay mismatch"))
                    row = dict(
                        dimension=d,
                        walk_length=depth,
                        misplaced_by_color_axis=witnesses(cube, s),
                        start=color_string(s),
                        scramble=" ".join(encode_move(cube.moves[i]) for i in scramble),
                        solution=" ".join(encode_move(cube.moves[i]) for i in moves),
                        length=len(moves),
                    )
                    f.write(json.dumps(row) + "\n")
                    lengths.append(len(moves))
                f.flush()
                print(d, depth, len(lengths), min(lengths), max(lengths), flush=True)


if __name__ == "__main__":
    main()
