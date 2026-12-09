"""Paired board-cluster intervals, including the existing stricter symmetry-disjoint panel."""

import argparse, json, sys
from pathlib import Path
import numpy as np


def group_intervals(diffs, ids):
    counts = np.bincount(ids)
    deltas = np.bincount(ids, weights=diffs)
    rng = np.random.default_rng(77631)
    draws = []
    for _ in range(50):
        ix = rng.integers(len(counts), size=(100, len(counts)))
        draws.extend(deltas[ix].sum(1) / counts[ix].sum(1))
    return [
        float(100 * diffs.mean()),
        *(100 * np.quantile(draws, [0.025, 0.975])).tolist(),
    ]


def audit(root, scores, comp, out):
    sys.path.insert(0, str(root))
    from symmetry import signatures
    from prepare import transitions

    transitions(root.parent)
    sig = {
        s: signatures(np.load(root / "dataset" / (s + ".npz")), root.parent)
        for s in ("train", "validation", "test")
    }
    exclude = set(sig["train"]) | set(sig["validation"])
    keys = np.array(sig["test"], dtype="V54")
    keep = np.array([s not in exclude for s in sig["test"]])
    z = np.load(root / "dataset/test.npz")
    y = z["y"].reshape(-1, 6)
    n = len(z["board"])
    rows = np.arange(len(y))
    by_name = {}
    for name, filename in scores.items():
        s = np.load(filename).reshape(-1, 6)
        by_name[name] = y[rows, s.argmax(-1)].reshape(n, 4).astype(int)
    results = {}
    for mask, names in [(np.ones(n, dtype=bool), "all"), (keep, "symmetry_disjoint")]:
        ids = (
            np.unique(keys[mask], return_inverse=True)[1]
            if names != "all"
            else np.arange(mask.sum())
        )
        curves = {nm: a[mask].mean(1) for nm, a in by_name.items()}
        results[names] = {
            "boards": int(mask.sum()),
            "classes": len(set(ids)),
            "accuracy": {k: float(v.mean()) for k, v in curves.items()},
            "paired_pp": {
                name: group_intervals(curves[comp] - v, ids)
                for name, v in curves.items()
                if name != comp
            },
        }
    out.write_text(json.dumps(results, indent=2) + "\n")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("drill", type=Path)
    p.add_argument("--compare", default="graph")
    p.add_argument("--score", action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    audit(a.drill, dict(s.split("=", 1) for s in a.score), a.compare, a.out)
