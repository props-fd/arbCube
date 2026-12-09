"""Non-neural supervised ranking with histogram-boosted trees on the same five-piece distance tables."""

import argparse, json
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from classical_witness import geometry
from learner import HERE


def inputs(x):
    return np.concatenate([x.reshape(*x.shape[:2], -1), geometry(x)], -1).astype(
        np.float32
    )


def score_tree(tree, x):
    blocks = []
    for i in range(0, len(x), 512):
        z = inputs(x[i : i + 512])
        blocks.append(
            tree.decision_function(z.reshape(-1, z.shape[-1])).reshape(len(z), 18)
        )
    return np.concatenate(blocks)


def main(a):
    d = np.load(a.cache / "train-labels.npz")
    t = np.load(a.cache / "train-x.npy", mmap_mode="r")
    e = np.load(a.cache / "additional-labels.npz")
    u = np.load(a.cache / "additional-x.npy", mmap_mode="r")
    n = len(t) + len(u)
    count = min(n, a.count)
    rng = np.random.default_rng(554)
    rows = rng.choice(n, count, replace=False)
    xx = np.concatenate((t[rows[rows < len(t)]], u[rows[rows >= len(t)] - len(t)]))
    y = np.concatenate(
        (d["y"][rows[rows < len(t)]], e["y"][rows[rows >= len(t)] - len(t)])
    )
    z = inputs(xx)
    del xx
    # Every optimal candidate and an equal-sized random sample of remaining turns per state.
    neg = rng.random(y.shape)
    neg[y.astype(bool)] = 2
    keep = (np.argsort(np.argsort(neg, 1), 1) < y.sum(1, keepdims=True)) | y.astype(
        bool
    )
    train = z[keep]
    labels = y[keep].astype(bool)
    del z
    vx = np.load(a.cache / "validation-x.npy")
    vy = np.load(a.cache / "validation-labels.npz")["y"]
    results = []
    best = float("inf")
    for leaves in (15, 31):
        model = HistGradientBoostingClassifier(
            max_leaf_nodes=leaves,
            learning_rate=0.12,
            early_stopping=False,
            random_state=15,
            l2_regularization=2,
            min_samples_leaf=30,
            warm_start=True,
        )
        for steps in (70, 140):
            model.set_params(max_iter=steps).fit(train, labels)
            score = score_tree(model, vx)
            prob = np.exp(score - score.max(1, keepdims=True))
            prob /= prob.sum(1, keepdims=True)
            loss = float(
                -np.mean(
                    ((vy / vy.sum(1, keepdims=True)) * np.log(prob.clip(1e-12))).sum(1)
                )
            )
            results.append(
                [
                    leaves,
                    steps,
                    loss,
                    float(vy[np.arange(len(vy)), score.argmax(1)].mean()),
                ]
            )
            print(results[-1], flush=True)
            if loss < best:
                best = loss
                retained = [leaves, steps]
                joblib.dump(model, a.out / "trees.joblib", compress=3)
    (a.out / "trees_fit.json").write_text(
        json.dumps(
            dict(
                training_states=count,
                training_candidates=len(train),
                negatives="one random negative per positive within each state, capped by available negatives",
                trials=results,
                selected=retained,
            ),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--count", type=int, default=80000)
    with threadpool_limits(limits=3):
        main(p.parse_args())
