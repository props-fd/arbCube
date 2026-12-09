"""Classical and boosted-ranking controls for an identical observation budget."""

import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from scipy.special import logsumexp
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from observations import HERE


def costs(x, w):
    h = x[:, :, 6:38].astype(np.float32).reshape(len(x), 18, 16, 2)
    z = h[..., 0] + w * h[..., 1] / 20
    return z[:, :, 0], z[:, :, 1:].min(-1)


def rule(x, w, beta):
    first, best = costs(x, w)
    return -best - beta * first


def quality(scores, y):
    prob = scores - logsumexp(scores, axis=1, keepdims=True)
    return (
        -float(((y / y.sum(1, keepdims=True)) * prob).sum(1).mean()),
        float(y[np.arange(len(y)), scores.argmax(1)].mean()),
    )


def features(x):
    h = x[:, :, 6:38].astype(np.float32).reshape(len(x), 18, 16, 2)
    h[:, :, :, 1] /= 20
    triple = x[:, :, 38:].astype(np.float32).reshape(len(x), 18, 20, 8)
    common = [h[:, :, 0, :]]
    for w in [0, 0.1, 0.25, 0.5, 1, 2]:
        s = h[:, :, 1:, 0] + w * h[:, :, 1:, 1]
        sort = np.sort(s, axis=-1)
        common.append(sort[:, :, [0, 1, 2, 5]])
    common.extend([triple.mean(2), triple.std(2), triple.max(2), triple.min(2)])
    return np.concatenate(common, axis=-1)


def fit(a):
    rng = np.random.default_rng(972)
    vx = np.load(a.cache / "validation.npy")
    vy = np.load(a.labels / "validation-labels.npz")["y"]
    vals = []
    for w in [0, 0.03, 0.1, 0.25, 0.5, 1, 2, 4]:
        c, f = costs(vx, w)
        for b in [0, 0.05, 0.1, 0.25, 0.5, 1, 2]:
            acc = quality(-f - b * c, vy)[1]
            vals.append((acc, w, b))
    best = max(vals, key=lambda k: k[0])
    print("classical", best, flush=True)
    data = []
    label = []
    for split in ["train", "additional"]:
        xx = np.load(a.cache / f"{split}.npy", mmap_mode="r")
        yy = np.load(a.labels / f"{split}-labels.npz")["y"]
        indexes = rng.choice(len(xx), int(round(a.n * len(xx) / 199999)), replace=False)
        for ix in np.array_split(indexes, max(1, len(indexes) // 1000)):
            positives = yy[ix].astype(bool)
            matched = rng.random(positives.shape) < (
                positives.sum(1, keepdims=True)
                / (18 - positives.sum(1, keepdims=True)).clip(1)
            )
            keep = positives | matched
            data.append(features(xx[ix])[keep])
            label.append(positives[keep])
    xx = np.concatenate(data)
    yy = np.concatenate(label)
    res = {
        "grid": vals,
        "w": best[1],
        "beta": best[2],
        "validation_classical_acc": best[0],
        "tree_examples": len(yy),
        "tree_pool": a.n,
    }
    fit = HistGradientBoostingClassifier(
        max_iter=180,
        learning_rate=0.12,
        max_leaf_nodes=31,
        min_samples_leaf=28,
        l2_regularization=2,
        early_stopping=False,
        random_state=527,
    )
    fit.fit(xx, yy)
    v = features(vx)
    tree = fit.decision_function(v.reshape(-1, v.shape[-1])).reshape(len(v), 18)
    r = rule(vx, best[1], best[2])
    grid = [0, 0.1, 0.5, 1, 2, 5, 10]
    aim = [quality(tree + t * r, vy) for t in grid]
    r_alpha = grid[np.argmax([u[1] for u in aim])]
    res.update(tree_validation=aim, tree_base_alpha=r_alpha)
    a.out.mkdir(exist_ok=True, parents=True)
    joblib.dump(fit, a.out / "triplet_tree.joblib", compress=3)
    (a.out / "classic.json").write_text(json.dumps(res, indent=2) + "\n")
    print("tree", r_alpha, aim, flush=True)


def scores(x, out):
    h = json.loads((out / "classic.json").read_text())
    ft = features(x)
    r = rule(x, h["w"], h["beta"])
    tree = (
        joblib.load(out / "triplet_tree.joblib")
        .decision_function(ft.reshape(-1, ft.shape[-1]))
        .reshape(len(x), 18)
    )
    return {"classical": r, "boosted": tree + h["tree_base_alpha"] * r}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--n", type=int, default=70000)
    with threadpool_limits(limits=2):
        fit(p.parse_args())
