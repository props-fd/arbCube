"""Post-evaluation physical-symmetry sensitivity for the target's two adjacent move faces."""

import argparse
import json
from pathlib import Path
import numpy as np
from prepare import HERE, transitions


def signatures(z, root):
    from cube import GOAL, apply

    # A proper cube rotation can fix or interchange U and R as an unordered pair.
    # Mapping all commands to their inverses is also induced by a reflecting plane
    # through both face normals. Work directly in the two-generator word.
    inv = np.array([2, 1, 0, 5, 4, 3])
    swap = np.array([3, 4, 5, 0, 1, 2])
    mappings = (np.arange(6), swap, inv, swap[inv])
    out = []
    for row, ds in zip(z["routes"], z["d"]):
        scramble = inv[row[3, : ds[3]][::-1]]
        out.append(min(apply(GOAL, m[scramble]).tobytes() for m in mappings))
    return out


def main(a):
    transitions(a.root)
    folds = {}
    for s in ("train", "validation", "test"):
        folds[s] = signatures(np.load(a.cache / f"{s}.npz"), a.root)
    refs = set(folds["train"]) | set(folds["validation"])
    overlaps = np.array([v in refs for v in folds["test"]])
    pred = np.load(a.out / "test_predictions.npz")
    y = pred["optimal"]
    idx = np.arange(len(y))[:, None]
    g = np.arange(4)[None]
    kept = ~overlaps
    record = {
        "board_automorphisms": "Four word mappings: keep or swap U/R, with or without reversing both quarter-turn senses. Grammar bits are permuted when swapping faces.",
        "n": len(kept),
        "shared_train_validation_symmetry_boards": int(overlaps.sum()),
        "retained_no_shared_symmetry_boards": int(kept.sum()),
        "distinct_test_symmetry_classes": len(set(folds["test"])),
        "accuracy_on_retained": {},
        "paired_graph_minus": {},
    }
    if kept.any():
        hits = {
            k: y[idx, g, pred[k]][kept].astype(int)
            for k in (
                "classical",
                "linear",
                "boost",
                "flat",
                "shared",
                "rewired",
                "graph",
            )
        }
        # Resampling equivalence classes accommodates multiple transformed test boards.
        _, ids = np.unique(
            np.array(folds["test"], dtype="V54")[kept], return_inverse=True
        )
        groups = np.bincount(ids)
        rng = np.random.default_rng(77631)
        draws = rng.integers(len(groups), size=(5000, len(groups)))
        for k, h in hits.items():
            record["accuracy_on_retained"][k] = float(h.mean())
            delta = (hits["graph"] - h).mean(1)
            sums = np.bincount(ids, weights=delta)
            bootstrap = sums[draws].sum(1) / groups[draws].sum(1)
            record["paired_graph_minus"][k] = [
                float(delta.mean()),
                *np.quantile(bootstrap, [0.025, 0.975]).tolist(),
            ]
    (a.out / "symmetry.json").write_text(json.dumps(record, indent=2) + "\n")
    print(record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--root", type=Path, default=HERE.parent)
    p.add_argument("--out", type=Path, default=HERE / "results")
    main(p.parse_args())
