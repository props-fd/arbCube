"""Summarize all eight degree-matched corrupted layouts and replay additional paths."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def rows(stem):
    return [
        json.loads(l)
        for l in (HERE / "results" / f"{stem}.jsonl").read_text().splitlines()
    ]


def estimates(matrix):
    # One axis for endpoints, one for graph layouts. The input may average
    # across the three 3D checkpoints, preserving dependence across all arms.
    delta = matrix[:, 0] - matrix[:, 1:].mean(1)
    draws = np.random.default_rng(445784).integers(len(delta), size=(10000, len(delta)))
    ci = np.quantile(delta[draws].mean(1), [0.025, 0.975])
    return {
        "grid_fraction": float(matrix[:, 0].mean()),
        "rewired_fraction": float(matrix[:, 1:].mean()),
        "paired_gain": float(delta.mean()),
        "ci95": list(ci),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--study", type=Path, default=HERE.parents[1] / "dimension_transfer"
    )
    ap.add_argument("--archive", type=Path)
    opts = ap.parse_args()
    sys.path.insert(0, str(opts.study / "solutions"))
    from puzzle import color_string, decode_move, load_engine, replay

    Cube = load_engine(opts.archive or opts.study.parents[1] / "cubetransfer.zip")
    summary = {}
    verified = 0
    for d in (3, 4, 5):
        cube = Cube("3" * d)
        reference = rows(f"{d}d")
        matrix = []
        for seed in range(3):
            suffix = f"_seed{seed}" if seed else ""
            others = rows(f"{d}d_rewires" + suffix)
            assert len(reference) == len(others) == 128
            obs = []
            for a, b in zip(reference, others):
                assert (a["case"], a["start"], a["scramble"]) == (
                    b["case"],
                    b["start"],
                    b["scramble"],
                )
                start = replay(
                    cube,
                    cube.solved,
                    [decode_move(t, cube) for t in a["scramble"].split()],
                )
                assert color_string(start) == a["start"]
                assert set(b["methods"]) == {f"matched_{i}_{seed}" for i in range(7)}
                for m in b["methods"].values():
                    if m["solution"] is not None:
                        path = [decode_move(t, cube) for t in m["solution"].split()]
                        assert (
                            len(path) == m["length"] <= 8
                            and m["table_suffix_turns"] == 0
                        )
                        assert cube.is_solved(replay(cube, start, path))
                        verified += 1
                hit = a["methods"][f"grid_{seed}"]["solution"] is not None
                alternatives = [a["methods"][f"rewired_{seed}"]] + [
                    b["methods"][f"matched_{i}_{seed}"] for i in range(7)
                ]
                obs.append([hit] + [m["solution"] is not None for m in alternatives])
            matrix.append(np.array(obs, dtype=int))
        mat = np.stack(matrix, axis=0)
        summary[d] = {
            "aggregated": estimates(mat.mean(axis=0)),
            "per_seed": {
                s: dict(
                    **estimates(m),
                    grid_count=int(m[:, 0].sum()),
                    rewired_counts=list(map(int, m[:, 1:].sum(0))),
                )
                for s, m in enumerate(matrix)
            },
        }
    (HERE / "results/robustness.json").write_text(
        json.dumps(
            {
                "dimensions": summary,
                "additional_verified": verified,
                "additional_attempts": 128 * 7 * 3 * 3,
            },
            indent=2,
        )
        + "\n"
    )
    print(verified, "additional complete solutions verified")


if __name__ == "__main__":
    main()
