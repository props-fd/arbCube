"""Compare matched source graph designs on paired, held-out hypercube endpoints."""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def summarize(directory, interventions, prior):
    result = {}
    source_log = json.loads((prior / "patches/results/training.json").read_text())
    result["source_validation_cross_entropy"] = {
        "grid": [min(r["val_losses"]) for r in source_log["runs"]],
        **{
            method: [
                min(
                    json.loads((directory / f"{method}_{s}.json").read_text())[
                        "validation_losses"
                    ]
                )
                for s in range(3)
            ]
            for method in ("self", "rewired")
        },
    }
    result["dimensions"] = {}
    for d in (3, 4, 5):
        grid_records = [
            json.loads(line)
            for line in (interventions / f"{d}d.jsonl").read_text().splitlines()
        ]
        assert len(grid_records) == 128
        wins = {
            "grid": np.array(
                [
                    [
                        r["methods"][f"grid_{s}"]["solution"] is not None
                        for s in range(3)
                    ]
                    for r in grid_records
                ]
            )
        }
        for method in ("rewired", "self"):
            matched = []
            for s in range(3):
                path = directory / f"{d}d_{method}_{s}.jsonl"
                controls = {
                    r["case"]: r for r in map(json.loads, path.read_text().splitlines())
                }
                assert len(controls) == len(grid_records)
                assert all(
                    controls[r["case"]]["start"] == r["start"]
                    and controls[r["case"]]["scramble"] == r["scramble"]
                    for r in grid_records
                )
                matched.append(
                    [controls[r["case"]]["solution"] is not None for r in grid_records]
                )
            wins[method] = np.array(matched).T

        contrasts = {}
        rng = np.random.default_rng(93822 + d)
        idx = rng.integers(0, len(grid_records), size=(10000, len(grid_records)))
        for method in ("rewired", "self"):
            diff = wins["grid"].astype(int) - wins[method]
            ci = np.percentile(diff.mean(axis=1)[idx].mean(axis=1), [2.5, 97.5])
            contrasts[f"grid_minus_{method}"] = {
                "mean": float(diff.mean()),
                "paired_endpoint_ci95": ci.tolist(),
                "grid_only_by_seed": (diff == 1).sum(axis=0).tolist(),
                "control_only_by_seed": (diff == -1).sum(axis=0).tolist(),
            }
        result["dimensions"][str(d)] = {
            "endpoints": len(grid_records),
            "counts_by_seed": {k: x.sum(axis=0).tolist() for k, x in wins.items()},
            "mean_solve_rates": {k: float(x.mean()) for k, x in wins.items()},
            "contrasts": contrasts,
        }
    (directory / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["dimensions"], indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prior-study", type=Path, required=True)
    ap.add_argument(
        "--interventions", type=Path, default=HERE.parent / "interventions/results"
    )
    args = ap.parse_args()
    summarize(HERE / "results", args.interventions, args.prior_study)
