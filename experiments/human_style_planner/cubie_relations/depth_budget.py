"""Measure the performance gained by giving a classical compact-table ranker one extra ply."""

import argparse
import json
from pathlib import Path
import numpy as np
from observations import HERE, TRANS, load, observe
from classical import costs

NEXT = np.array([[a for a in range(18) if a // 3 != m // 3] for m in range(18)])


def main(a):
    lib = load()
    out = {}
    best = (0.0, 0.0)
    for n in ["validation", "extra", "fresh", "official"]:
        source = np.load((a.cache if n == "fresh" else a.labels) / f"{n}-labels.npz")
        s = source["s"]
        y = source["y"]
        grid = (
            [(w, b) for w in (0, 0.1, 0.25, 0.5, 1.0) for b in (0, 0.1, 0.25, 0.5, 1.0)]
            if n == "validation"
            else [best]
        )
        preds = {g: [] for g in grid}
        for i in range(0, len(s), 80):
            roots = s[i : i + 80]
            child = TRANS[
                np.arange(6), np.arange(18)[:, None], roots[:, None, :]
            ].reshape(-1, 6)
            obs = observe(lib, child)
            for w, b in grid:
                first, beyond = costs(obs, w)
                cost = beyond + b * first
                c = cost.reshape(len(roots), 18, 18)[:, np.arange(18)[:, None], NEXT]
                preds[(w, b)].extend(c.min(-1).argmin(-1))
        hit = {g: float(y[np.arange(len(y)), p].mean()) for g, p in preds.items()}
        if n == "validation":
            best = max(hit, key=hit.get)
        out[n] = dict(
            n=len(s),
            correct=int(y[np.arange(len(y)), preds[best]].sum()),
            accuracy=hit[best],
        )
        np.save(a.cache / f"{n}-deepclassic.npy", preds[best])
        print(n, best, out[n], flush=True)
    (a.out / "classical_extra_ply.json").write_text(
        json.dumps(dict(weight=best[0], beta=best[1], scores=out), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    main(p.parse_args())
