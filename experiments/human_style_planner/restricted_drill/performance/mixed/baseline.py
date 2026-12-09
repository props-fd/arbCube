"""Tune the same-input classical lower bound and boosted-tree ranker on validation."""

import argparse, json, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from joblib import dump


def load(data, split):
    zz = np.load(data / (split + ".npz"))
    a = np.concatenate((zz["x"], zz["base"]), -1)
    y = zz["y"].reshape(-1, 6)
    return a, y


def geometry(a):
    a = a.astype("f4")
    mx = a.max(-1)
    avg = a.mean(-1)
    mask = a[..., 0] != 255
    root = a[:, :, 0]
    leaf = a[:, :, 1:]
    lb = mx[:, :, 1:]
    li = np.argmin(lb + avg[:, :, 1:] * 0.05, axis=2)
    best = np.take_along_axis(leaf, li[:, :, None, None], axis=2)[:, :, 0, :]
    stats = np.stack(
        (
            mx[:, :, 0],
            avg[:, :, 0],
            lb.min(2),
            avg[:, :, 1:].min(2),
            (lb == lb.min(2, keepdims=True)).sum(2),
        ),
        axis=-1,
    )
    leaf_min = leaf.min(2)
    return np.concatenate((root, best, leaf_min, stats), -1), mask[:, :, 0]


def hand(x, vals):
    alpha, gamma, beta = vals
    h = x.max(-1) + alpha * x.mean(-1)
    root = h[:, :, 0]
    leaf = h[:, :, 1:].min(2)
    return -np.maximum(root, leaf + gamma) - beta * root


def measure(z, y):
    return float(y[np.arange(len(y)), z.argmax(1)].mean())


def main(data, out, test):
    out.mkdir(exist_ok=True)
    with threadpool_limits(3):
        a, y = load(data, "validation")
        grid = []
        for w in (0, 0.05, 0.15, 0.35, 0.65, 1.0):
            for g in (0.0, 0.5, 1.0, 1.5):
                for b in (0.0, 0.15, 0.5, 1.0):
                    q = (w, g, b)
                    s = hand(a, q)
                    grid.append((measure(s, y), q))
        acc, q = max(grid, key=lambda v: v[0])
        vals, legal = geometry(a)
        xtr, ytr = load(data, "train")
        X, L = geometry(xtr)
        del xtr
        summaries = []
        for leaves in (31, 95):
            tree = HistGradientBoostingClassifier(
                max_leaf_nodes=leaves,
                max_iter=200,
                learning_rate=0.1,
                early_stopping=False,
                random_state=5931,
            )
            tree.fit(X[L], ytr[L])
            z = np.full(legal.shape, -100.0)
            z[legal] = tree.decision_function(vals[legal])
            score = measure(z, y)
            print("boost", leaves, score, flush=True)
            if not summaries or score > max(r["validation"] for r in summaries):
                best = tree
            summaries.append({"leaves": leaves, "validation": score})
        res = {"params": q, "validation_hand": acc, "boost_grid": summaries}
        dump(best, out / "boost.joblib", compress=3)
        if test:
            tx, ty = load(data, "test")
            f, ok = geometry(tx)
            p = np.full(ok.shape, -100.0)
            p[ok] = best.decision_function(f[ok])
            hh = hand(tx, q)
            np.save(out / "hand_scores.npy", hh)
            np.save(out / "boost_scores.npy", p.astype("f4"))
            res.update(test_hand=measure(hh, ty), test_boost=measure(p, ty))
        (out / "classical.json").write_text(json.dumps(res, indent=2))
        print(res, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data2"))
    p.add_argument("--out", type=Path, default=Path("classical"))
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    main(args.data, args.out, args.test)
