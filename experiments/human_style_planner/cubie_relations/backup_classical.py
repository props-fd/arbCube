"""Apply the learned tree value estimator to exactly the same candidate successors."""

import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from observations import HERE, TRANS
from value_observations import tables, state_observations
from memory_classic import SECOND


def main(a):
    tabs = tables()
    tree = joblib.load(a.out / "value_tree.joblib")
    results = {}
    for n in ["validation", "extra", "official", "fresh"]:
        z = np.load((a.cache if n == "fresh" else a.labels) / f"{n}-labels.npz")
        s = z["s"]
        y = z["y"]
        firstd = []
        secondd = []
        for i in range(0, len(s), 96):
            st = s[i : i + 96]
            ch = TRANS[np.arange(6), np.arange(18)[:, None], st[:, None, :]]
            grand = TRANS[np.arange(6), SECOND[:, :, None], ch[:, :, None, :]]
            x = state_observations(
                np.concatenate([ch[:, :, None, :], grand], 2).reshape(-1, 6), tabs
            )
            v = (x[:, 27:].max(1) + tree.predict(x)).reshape(len(st), 18, 16)
            firstd.append(v[:, :, 0])
            secondd.append(v[:, :, 1:].min(-1))
        first = np.concatenate(firstd)
        secondary = np.concatenate(secondd)
        if n == "validation":
            ws = [0, 0.05, 0.15, 0.35, 0.7, 1.5]
            beta = max(
                ws,
                key=lambda w: y[
                    np.arange(len(s)), (secondary + w * first).argmin(1)
                ].mean(),
            )
        pred = (secondary + beta * first).argmin(1)
        results[n] = float(y[np.arange(len(s)), pred].mean())
        np.save(a.cache / f"{n}-backup_tree.npy", pred)
        print(n, beta, results[n], flush=True)
    (a.out / "backup_classical.json").write_text(
        json.dumps(dict(selected_beta=beta, accuracy=results), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    with threadpool_limits(limits=3):
        main(p.parse_args())
