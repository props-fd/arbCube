"""Paired uncertainty and independent replay of every intervention arm."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MODES = ("grid", "rewired", "self")


def analyze(rows):
    successes = {
        m: np.array(
            [
                [r["methods"][f"{m}_{s}"]["solution"] is not None for s in range(3)]
                for r in rows
            ],
            dtype=int,
        )
        for m in MODES
    }

    def compare(control):
        paired = successes["grid"] - successes[control]
        by_case = paired.mean(axis=1)
        rng = np.random.default_rng(445784)
        index = rng.integers(len(by_case), size=(10000, len(by_case)))
        limits = np.quantile(by_case[index].mean(axis=1), [0.025, 0.975])
        return {
            "difference": float(by_case.mean()),
            "ci95": list(limits),
            "grid_only_by_seed": list(map(int, (paired == 1).sum(0))),
            "control_only_by_seed": list(map(int, (paired == -1).sum(0))),
        }

    return {
        "cases": len(rows),
        "counts": {k: list(map(int, v.sum(0))) for k, v in successes.items()},
        "fractions": {k: float(v.mean()) for k, v in successes.items()},
        "paired": {c: compare(c) for c in ("rewired", "self")},
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--study", type=Path, default=HERE.parents[1] / "dimension_transfer"
    )
    ap.add_argument("--archive", type=Path)
    args = ap.parse_args()
    sys.path.insert(0, str(args.study / "solutions"))
    from puzzle import color_string, decode_move, load_engine, replay

    Cube = load_engine(args.archive or args.study.parents[1] / "cubetransfer.zip")
    result = {}
    verified = 0
    for dimension in (3, 4, 5):
        cube = Cube("3" * dimension)
        rows = [
            json.loads(row)
            for row in (HERE / f"results/{dimension}d.jsonl").read_text().splitlines()
        ]
        assert len(rows) == 128 == len({row["start"] for row in rows})
        assert {r["case"] for r in rows} == set(range(1, 129))
        for row in rows:
            scramble = [decode_move(t, cube) for t in row["scramble"].split()]
            start = replay(cube, cube.solved, scramble)
            assert len(scramble) == 6 and color_string(start) == row["start"]
            assert set(row["methods"]) == {f"{m}_{s}" for m in MODES for s in range(3)}
            for info in row["methods"].values():
                if info["solution"] is None:
                    continue
                path = [decode_move(t, cube) for t in info["solution"].split()]
                assert info["length"] == len(path) <= 8
                assert info["table_suffix_turns"] == 0 and cube.is_solved(
                    replay(cube, start, path)
                )
                verified += 1
        result[dimension] = analyze(rows)
    print(verified, "complete solutions verified")
    output = {"dimensions": result, "verified": verified, "attempts": 128 * 3 * 3 * 3}
    (HERE / "results/summary.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
