"""Matched classical policy estimating the 18 canonical next-turn probabilities."""

import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from goal_policy import join, successor_table
from features import HERE


def features(state, grip, slot):
    successor, dist = successor_table()
    dest = successor[state]
    pieces = np.concatenate([state[:, None], dest], axis=1)
    return np.column_stack([pieces // 24, pieces % 24, dist[pieces], grip, slot])


def main(args):
    d = np.load(args.actions)
    raw = np.load(args.data)
    t = d["split"] == 0
    x = features(d["state"], d["grip"], d["slot"])
    y = d["target"]
    index = {s: [join(raw, d, k, s) for k in [0, 1]] for s in (1, 2)}
    labels = raw["label"][(raw["split"] == 1) & (raw["observed"] == 2)]
    v = np.concatenate([ii[np.arange(len(ii)), labels] for ii in index[1]])
    # A multiclass tree model uses the same candidate-relative action labels as the networks.
    best = np.inf
    sweep = []
    for leaves in [15, 31]:
        clf = HistGradientBoostingClassifier(
            max_iter=65,
            max_leaf_nodes=leaves,
            min_samples_leaf=32,
            l2_regularization=2.0,
            learning_rate=0.15,
            early_stopping=False,
            warm_start=True,
            random_state=224,
        )
        for steps in [65, 150]:
            clf.set_params(max_iter=steps).fit(x[t], y[t])
            q = clf.predict_proba(x[v])
            nll = float(-np.log(q[np.arange(len(v)), y[v]].clip(1e-12)).mean())
            sweep.append([leaves, steps, nll])
            if nll < best:
                best = nll
                joblib.dump(clf, args.out / "action_tree.joblib", compress=4)
                print(leaves, steps, round(nll, 4), flush=True)
    clf = joblib.load(args.out / "action_tree.joblib")
    for split, name in [(1, "val"), (2, "test")]:
        parts = []
        for ii in index[split]:
            i = ii.flatten()
            q = clf.predict_proba(x[i])
            parts.append(
                np.log(q[np.arange(len(i)), y[i]].clip(1e-12)).reshape(ii.shape)
            )
        np.save(args.out / f"action_tree_{name}.npy", np.stack(parts, -1))
    (args.out / "action_tree.json").write_text(
        json.dumps(dict(validation=sweep, nll=best), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--actions", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    with threadpool_limits(limits=2):
        main(p.parse_args())
