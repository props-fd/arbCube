"""Pair all validation-selected two-ply value and reference decisions on the same positions."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
from observations import HERE, ROOT

sys.path.insert(0, str(ROOT / "pattern_witness"))
from score import cluster


def main(a):
    res = {}
    for k in ["extra", "fresh", "official"]:
        labels = np.load((a.cache if k == "fresh" else a.labels) / f"{k}-labels.npz")
        y = labels["y"]
        d = labels["d"]
        methods = dict(np.load(a.out / f"backup_{k}.npz"))
        methods.update(dict(np.load(a.out / f"topology_{k}.npz")))
        methods["small_trees"] = np.load(a.cache / f"{k}-backup_tree.npy")
        methods["two_ply_classical"] = np.load(a.out / f"{k}_rows.npz")["classical"]
        methods["three_ply_classical"] = np.load(a.cache / f"{k}-deepclassic.npy")
        groups = (
            np.load(a.labels / "meta.npz")["competitions"]
            if k == "extra"
            else np.arange(len(y))
        )
        _, inv = np.unique(groups, return_inverse=True)
        hit = {m: y[np.arange(len(y)), p].astype(int) for m, p in methods.items()}
        res[k] = dict(
            n=len(y),
            scores={
                m: dict(
                    correct=int(h.sum()),
                    accuracy=float(h.mean()),
                    depth9plus=float(h[d >= 9].mean()),
                )
                for m, h in hit.items()
            },
            paired={
                m: cluster(hit["v_graph"] - h, inv)
                for m, h in hit.items()
                if m != "v_graph"
            },
        )
        np.savez_compressed(a.out / f"full_backup_{k}.npz", **methods)
    (a.out / "backup_comparisons.json").write_text(json.dumps(res, indent=2) + "\n")
    print({m: stats["accuracy"] for m, stats in res["extra"]["scores"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    main(p.parse_args())
