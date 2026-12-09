"""Additional weight-sharing and topology controls at the three-table intermediate budget."""

import argparse, json
import numpy as np
from pathlib import Path
from learner import HERE, fit
from coverage import COLUMNS, masked
from score import graph_scores, load_models, cluster


def main(a):
    k = 3
    cols = COLUMNS[k]
    local = a.cache / "coverage-3"
    folder = a.out / "coverage/3"
    masked(local, a.cache, cols, 30000)
    fit(
        argparse.Namespace(
            cache=local,
            out=folder,
            count=30000,
            seed=606,
            rows_per_epoch=6000,
            epochs=12,
            modes=["rewired", "factorized"],
            width=[12],
            batch=256,
            device=a.device,
        )
    )
    models, names = load_models(folder)
    x = np.load(a.cache / "extra-x.npy", mmap_mode="r")[..., cols]
    y = np.load(a.cache / "extra-labels.npz")["y"]
    meta = np.load(a.cache / "meta.npz")
    _, inv = np.unique(meta["competitions"], return_inverse=True)
    hits = {
        k: y[np.arange(len(y)), graph_scores(m, x).argmax(1)].astype(int)
        for k, m in models.items()
    }
    result = dict(
        accuracy={k: float(np.mean(v)) for k, v in hits.items()},
        models=names,
        paired={
            k: cluster(hits["graph"] - v, inv) for k, v in hits.items() if k != "graph"
        },
    )
    (a.out / "coverage_three_controls.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--device", default="cpu")
    main(p.parse_args())
