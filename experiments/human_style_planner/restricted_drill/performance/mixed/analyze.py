"""Summarize paired confidence intervals of the shallow and deeper reports."""

from pathlib import Path
import sys, json
import numpy as np
from sensitivity import group_intervals


def report(root, near, far, output, models, reference):
    record = {}
    for fold, filename in [("near", near), ("far", far)]:
        d = np.load(filename)
        y = d["y"].reshape(-1, 6)
        boards = d["board"]
        n = len(boards)
        rows = np.arange(len(y))
        vals = {}
        for name, pair in models.items():
            scr = np.load(root / pair[fold]).reshape(len(y), 6)
            vals[name] = y[rows, scr.argmax(1)].reshape(n, 4).mean(1)
        metrics = {
            k: {"correct": int(np.round(v.sum() * 4)), "accuracy": v.mean()}
            for k, v in vals.items()
        }
        record[fold] = {
            "n_boards": n,
            "metrics": metrics,
            "paired_difference_pp": {
                k: group_intervals(vals[reference] - v, np.arange(n))
                for k, v in vals.items()
                if k != reference
            },
        }
    output.write_text(json.dumps(record, indent=2) + "\n")
    return record


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("near", type=Path)
    p.add_argument("far", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--scores", action="append", help="model=near_scores.npy,far_scores.npy"
    )
    p.add_argument("--ref", default="graph")
    a = p.parse_args()
    models = {}
    for item in a.scores:
        name, files = item.split("=", 1)
        n, f = files.split(",")
        models[name] = {"near": n, "far": f}
    report(Path("."), a.near, a.far, a.out, models, a.ref)
