"""Produce the held-out source-domain reference for the frozen neighborhood intervention."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--study", type=Path, default=HERE.parents[1] / "dimension_transfer"
    )
    ap.add_argument("--archive", type=Path)
    args = ap.parse_args()
    sys.path.insert(0, str(args.study / "patches"))
    from patch import source_data
    from puzzle import color_string, encode_move, load_engine, sample

    cube = load_engine(args.archive or args.study.parents[1] / "cubetransfer.zip")(
        "333"
    )
    excluded = {
        s.astype(np.uint8).tobytes()
        for length in (4, 6, 8)
        for s, _ in sample(cube, length, 48, 513280)
    }
    source_data(cube, 16384, 1865, excluded)
    source_data(cube, 2048, 4241, excluded)
    count = 0
    with (HERE / "results/source_cases.jsonl").open("w") as out:
        for state, moves in sample(cube, 6, 2000, 247839):
            if state.astype(np.uint8).tobytes() in excluded:
                continue
            count += 1
            turns = " ".join(encode_move(cube.moves[m]) for m in moves)
            row = {
                "dimension": 3,
                "case": count,
                "start": color_string(state),
                "scramble": turns,
                "walk_length": 6,
            }
            out.write(json.dumps(row) + "\n")
            if count == 128:
                break
    assert count == 128


if __name__ == "__main__":
    main()
