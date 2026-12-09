"""Classical pair-choice models with the same piece histories and orientation data."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent


def tree_features(raw, mask):
    hot = np.eye(24, dtype=np.uint8)[raw[..., :6]].reshape(*raw.shape[:2], -1)
    grip = np.eye(6, dtype=np.uint8)[raw[..., 6:12]].reshape(*raw.shape[:2], -1)
    slots = np.broadcast_to(np.arange(4), mask.shape)
    n = np.broadcast_to(mask.sum(1)[:, None], mask.shape)
    return np.concatenate([hot, grip, raw, slots[..., None], n[..., None]], -1)


def scores(tree, features, mask):
    pred = tree.decision_function(features.reshape(-1, features.shape[-1])).reshape(
        mask.shape
    )
    logits = np.where(mask, pred, -1e5)
    exp = np.exp(logits - logits.max(1, keepdims=True))
    return exp / exp.sum(1, keepdims=True)


def main(args):
    d = np.load(args.data)
    mask, y, fold = d["available"], d["label"], d["split"]
    x = tree_features(d["features"], mask)
    q = np.arange(4)[None, :] == y[:, None]
    train, val, test = [fold == i for i in (0, 1, 2)]
    best = float("inf")
    sweep = []
    for leaves in (15, 31):
        clf = HistGradientBoostingClassifier(
            max_leaf_nodes=leaves,
            max_iter=100,
            min_samples_leaf=35,
            early_stopping=False,
            l2_regularization=2.0,
            learning_rate=0.12,
            random_state=224,
            warm_start=True,
        )
        for num in (100, 240):
            clf.set_params(max_iter=num)
            clf.fit(x[train][mask[train]], q[train][mask[train]])
            p = scores(clf, x[val], mask[val])
            loss = -np.log(p[np.arange(len(p)), y[val]]).mean()
            sweep.append([leaves, num, float(loss)])
            if loss < best:
                best = loss
                chosen = [leaves, num]
                joblib.dump(clf, args.out / "boosted.joblib", compress=3)
    tree = joblib.load(args.out / "boosted.joblib")
    np.save(args.out / "boosted.npy", scores(tree, x[test], mask[test]))
    print("Classical validation sweep", sweep, chosen, flush=True)
    (args.out / "boosted.json").write_text(
        json.dumps(dict(grid=sweep, retained=chosen), indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    with threadpool_limits(limits=2):
        main(parser.parse_args())
