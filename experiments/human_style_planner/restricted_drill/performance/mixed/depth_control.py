"""Same-input two-turn heuristic and boosted ranker trained on original and deeper boards."""

from pathlib import Path
import json
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from scipy.special import logsumexp
from joblib import dump
from boost2 import features
from baseline import measure


def read(folder, side, split):
    z = np.load(folder / f"{side}_{split}.npz")
    x = z["x"].astype("f4")
    m = x[..., 0] != 255
    x[..., 16:32] *= 0.25
    x[~m] = 255
    y = z["y"]
    return x, y


def score(x, q):
    w, beta, gamma = q
    h = x.max(-1) + w * np.concatenate((x[..., 16:32], x[..., 32:]), -1).mean(-1)
    hroot = h[:, :, 0]
    return -np.maximum(hroot, h[:, :, 1:].min(-1) + gamma) - beta * hroot


def ce(s, y):
    l = s - logsumexp(s, axis=1, keepdims=True)
    return float(-(y * l).sum(1).__truediv__(y.sum(1)).mean())


def main(root=Path("curriculum"), out=Path("depth_controls"), regularized=False):
    def calibrated(tree, x):
        val = tree.decision_function(x)
        return np.clip(val, -15, 15) if regularized else val

    out.mkdir(exist_ok=True)
    feat = []
    labels = []
    for side in ("near", "far"):
        x, y = read(root, side, "train")
        f, l = features(x)
        feat.append(f[l])
        labels.append(y[l])
        del x, y, f, l
    X = np.concatenate(feat)
    Y = np.concatenate(labels)
    del feat, labels
    splits = [read(root, s, "validation") for s in ("near", "far")]
    valfeatures = [features(x) for x, y in splits]
    # Compare each model at its validation-selected temperature to handle different scales.
    configs = []
    temps = (1.0, 2.0, 3.0, 5.0)
    for w in (0, 0.1, 0.3, 0.65, 1.0):
        for b in (0, 0.15, 0.5):
            for g in (0.5, 1.0, 1.5):
                q = (w, b, g)
                s = [score(x, q) for x, y in splits]
                for t in temps:
                    losses = [ce(v * t, y) for v, (x, y) in zip(s, splits)]
                    configs.append(((losses[0] + 2 * losses[1]) / 3, q, t))
    _, hq, ht = min(configs, key=lambda row: row[0])
    handval = [score(x, hq) * ht for x, y in splits]
    print(
        "classical validation",
        hq,
        ht,
        [measure(v, y) for v, (x, y) in zip(handval, splits)],
        flush=True,
    )
    best = None
    listing = []
    for leaves in (31, 95):
        tree = HistGradientBoostingClassifier(
            l2_regularization=float(regularized),
            max_leaf_nodes=leaves,
            max_iter=230,
            learning_rate=0.10,
            early_stopping=False,
            random_state=8141,
        )
        tree.fit(X, Y)
        predictions = []
        for f, l in valfeatures:
            v = np.zeros(l.shape)
            v[l] = calibrated(tree, f[l])
            predictions.append(v)
        for wt in (0, 0.5, 1.0, 2.0):
            for t in (0.5, 1.0, 2.0):
                s = [t * v + wt * h for v, h in zip(predictions, handval)]
                s = [np.where(l, k, -1000) for k, (f, l) in zip(s, valfeatures)]
                c = [ce(v, y) for v, (x, y) in zip(s, splits)]
                loss = (c[0] + 2 * c[1]) / 3
                listing.append(
                    {
                        "leaves": leaves,
                        "weight_h": wt,
                        "temperature": t,
                        "selection": loss,
                        "near": measure(s[0], splits[0][1]),
                        "far": measure(s[1], splits[1][1]),
                    }
                )
                if best is None or loss < best[0]:
                    best = (loss, tree, wt, t)
        print(
            "boost validation", min(listing, key=lambda v: v["selection"]), flush=True
        )
    stats = {
        "logit_clip": 15 if regularized else None,
        "regularized": regularized,
        "hand_grid": {"w_beta_gamma": hq, "temperature": ht},
        "boost_grid": listing,
        "selected": min(listing, key=lambda v: v["selection"]),
    }
    dump(best[1], out / "boost.joblib", compress=3)
    for side in ("near", "far"):
        x, y = read(root, side, "test")
        f, l = features(x)
        hh = score(x, hq) * ht
        raw = np.zeros(l.shape)
        raw[l] = calibrated(best[1], f[l])
        pred = np.where(l, best[3] * raw + best[2] * hh, -1000)
        for k, v in [("hand", hh), ("boost", pred)]:
            stats[k + "_" + side] = measure(v, y)
            np.save(out / f"{k}_{side}.npy", v.astype("f4"))
    (out / "selection.json").write_text(json.dumps(stats, indent=2))
    print(
        [stats[f"{k}_{d}"] for k in ["hand", "boost"] for d in ["near", "far"]],
        flush=True,
    )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("curriculum"))
    parser.add_argument("--out", type=Path, default=Path("depth_controls"))
    parser.add_argument("--regularized", action="store_true")
    a = parser.parse_args()
    with threadpool_limits(3):
        main(a.data, a.out, a.regularized)
