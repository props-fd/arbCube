"""A validation-selected boosted tree baseline trained on every legal first command."""

import argparse
from pathlib import Path
import json
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
from train import unpack, metrics, geometry, HERE


def design(x):
    f, m = geometry(x)
    shape = x.shape
    # Candidate-relative fixed ordering of six second moves, action identity and all fitted summaries.
    a = np.broadcast_to(np.eye(6, dtype=np.float32)[None], (len(x), 6, 6))
    return np.concatenate([x.reshape(len(x), 6, -1).astype("f4"), a, f], -1), m


def score(model, x):
    f, m = design(x)
    out = np.full(m.shape, -1e4)
    out[m] = model.predict(f[m])
    return out


def main(a):
    x, y = unpack(np.load(a.cache / "train.npz"))
    v, vy = unpack(np.load(a.cache / "validation.npz"))
    f, m = design(x)
    vtarget = y / y.sum(1, keepdims=True)
    best = np.inf
    trials = []
    for leaves in [15, 31]:
        model = HistGradientBoostingRegressor(
            learning_rate=0.11,
            max_leaf_nodes=leaves,
            min_samples_leaf=45,
            l2_regularization=1.0,
            max_iter=60,
            warm_start=True,
            early_stopping=False,
            random_state=273,
        )
        for it in [60, 160]:
            model.set_params(max_iter=it)
            model.fit(f[m], vtarget[m])
            raw = score(model, v)
            for temperature in [3.0, 5.0, 8.0, 12.0]:
                s = metrics(raw * temperature, vy)
                trials.append(
                    dict(leaves=leaves, iterations=it, temperature=temperature, **s)
                )
                if s["ce"] < best:
                    best = s["ce"]
                    joblib.dump(
                        (model, temperature), a.out / "boost.joblib", compress=3
                    )
    (a.out / "boost.json").write_text(
        json.dumps(
            {"validation": trials, "picked": min(trials, key=lambda r: r["ce"])},
            indent=2,
        )
        + "\n"
    )
    print("boost", min(trials, key=lambda r: r["ce"]), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    with threadpool_limits(limits=3):
        main(p.parse_args())
