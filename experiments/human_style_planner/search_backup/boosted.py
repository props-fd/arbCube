"""Nonlinear tabular baseline on the same learned leaf estimates and depth-three neighborhoods."""

import argparse
from pathlib import Path
import json
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
from threadpoolctl import threadpool_limits
from train_tree import arrays, cb, summarize

HERE = Path(__file__).resolve().parent


def calibrated(tree, features, alpha):
    scores = tree.decision_function(features.reshape(-1, features.shape[-1])).reshape(
        *features.shape[:2]
    )
    return features[:, :, -1] + alpha * scores


def fit(cache, out):
    tx, ty = arrays(cache, "train")
    vx, vy = arrays(cache, "validation")
    x = cb(tx, 3)
    v = cb(vx, 3)
    trials = []
    best = float("inf")
    for leaves in [15, 31]:
        tree = HistGradientBoostingClassifier(
            max_leaf_nodes=leaves,
            max_iter=75,
            learning_rate=0.12,
            early_stopping=False,
            warm_start=True,
            l2_regularization=1.0,
            random_state=449,
        )
        for n in [75, 175]:
            tree.set_params(max_iter=n).fit(x.reshape(-1, x.shape[-1]), ty.reshape(-1))
            res = tree.decision_function(v.reshape(-1, v.shape[-1])).reshape(len(v), 18)
            # Supply the same fixed hand-crafted prior as the neural families, calibrating the added evidence on validation.
            base = v[:, :, -1]
            alpha = float(
                minimize_scalar(
                    lambda a: summarize(base + a * res, vy)["loss"],
                    bounds=(0.0, 3.0),
                    method="bounded",
                ).x
            )
            z = base + alpha * res
            m = summarize(z, vy)
            trials.append(dict(leaves=leaves, iterations=n, alpha=alpha, **m))
            print(trials[-1], flush=True)
            if m["loss"] < best:
                best = m["loss"]
                joblib.dump(tree, out / "boosted.joblib", compress=3)
    (out / "boosted.json").write_text(
        json.dumps(
            dict(trials=trials, selected=min(trials, key=lambda v: v["loss"])), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    import torch

    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    torch.set_num_threads(1)
    with threadpool_limits(limits=2):
        fit(a.cache, a.out)
