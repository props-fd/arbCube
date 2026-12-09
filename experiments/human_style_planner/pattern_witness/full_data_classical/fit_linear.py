"""Fit classical 27-feature conditional logistic rankers on all neural training states."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits


def evaluate(raw, y, weights):
    z = raw @ weights
    logp = z - logsumexp(z, axis=1, keepdims=True)
    return dict(
        loss=float(-(logp * (y / y.sum(1, keepdims=True))).sum(1).mean()),
        accuracy=float(y[np.arange(len(y)), z.argmax(1)].mean()),
    )


def fit(args):
    splits = ("train", "additional")
    x = np.concatenate(
        [np.load(args.work / f"{s}-geometry.npy", mmap_mode="r") for s in splits]
    )
    y = np.concatenate([np.load(args.cache / f"{s}-labels.npz")["y"] for s in splits])
    assert len(x) == len(y) and (y.sum(1) > 0).all()
    vx = np.load(args.work / "validation-geometry.npy")
    vy = np.load(args.cache / "validation-labels.npz")["y"]
    x -= x.mean(1, keepdims=True)
    # Whiten nearly collinear order statistics. Penalize coefficients in the same
    # per-feature normalized coordinates as the original validation-only fit.
    f = x.reshape(-1, 27)
    cov = np.zeros((27, 27))
    for i in range(0, len(f), 60000):
        g = f[i : i + 60000].astype(np.float64)
        cov += g.T @ g
    cov /= len(f)
    scale = np.sqrt(cov.diagonal()).clip(0.02)
    e, u = np.linalg.eigh(cov / scale[:, None] / scale[None, :])
    t = (u / np.sqrt(np.maximum(e, 1e-5))) @ u.T
    transform = t / scale[:, None]
    for i in range(0, len(f), 60000):
        f[i : i + 60000] = f[i : i + 60000] @ transform
    y = y.astype("f4")
    target = y / y.sum(1, keepdims=True)
    normal = t.T @ t
    n = len(y)
    # All full-batch objectives share the same cached design and optimal move sets.
    specs = [
        ("uniform_optimal", 0.0001),
        ("uniform_optimal", 0.001),
        ("uniform_optimal", 0.01),
        ("optimal_set_mass", 0.001),
        ("optimal_set_mass", 0.01),
    ]
    trials, models = [], []
    for name, reg in specs:
        initial = np.zeros(27)

        def loss(p):
            w = p.astype(np.float32)
            cost = 0.0
            grad = np.zeros(27)
            for first in range(0, n, 8192):
                v = x[first : first + 8192]
                s = v.reshape(-1, 27) @ w
                s = s.reshape(-1, 18)
                top = s.max(1, keepdims=True)
                exp = np.exp(s - top)
                total = exp.sum(1, keepdims=True)
                prob = exp / total
                tar = target[first : first + len(v)]
                if name == "uniform_optimal":
                    cost += (np.log(total[:, 0]) + top[:, 0] - (s * tar).sum(1)).sum(
                        dtype=np.float64
                    )
                else:
                    valid = y[first : first + len(v)]
                    s2 = np.where(valid, s, -np.inf)
                    max2 = s2.max(1, keepdims=True)
                    exp2 = np.exp(s2 - max2)
                    s2sum = exp2.sum(1, keepdims=True)
                    cost += (
                        np.log(total[:, 0])
                        + top[:, 0]
                        - np.log(s2sum[:, 0])
                        - max2[:, 0]
                    ).sum(dtype=np.float64)
                    tar = exp2 / s2sum
                grad += v.reshape(-1, 27).T @ (prob - tar).ravel()
            return cost / n + 0.5 * reg * (p @ normal @ p), grad / n + reg * (
                normal @ p
            )

        # Damp numerically null directions without changing the raw feature score.
        init_hess = np.linalg.inv(np.eye(27) + reg * normal)
        init_hess = (init_hess + init_hess.T) / 2
        opt = minimize(
            loss,
            initial,
            jac=True,
            method="BFGS",
            options=dict(maxiter=65, gtol=2e-5, hess_inv0=init_hess),
        )
        w = transform @ opt.x
        val = evaluate(vx, vy, w)
        row = dict(
            objective=name,
            regularization=reg,
            steps=int(opt.nit),
            gradient_inf=float(abs(opt.jac).max()),
            train_objective=float(opt.fun),
            validation=val,
        )
        trials.append(row)
        models.append(w)
        print(row, flush=True)
        # Use all positive moves as targets for both likelihoods. Use top-1 accuracy
        # on the fixed validation set to choose the most competitive ranker; break ties by cross entropy.
        pick = max(
            range(len(trials)),
            key=lambda j: (
                trials[j]["validation"]["accuracy"],
                -trials[j]["validation"]["loss"],
            ),
        )
        same = min(
            [
                j
                for j in range(len(trials))
                if trials[j]["objective"] == "uniform_optimal"
            ],
            key=lambda j: trials[j]["validation"]["loss"],
        )
        args.out.mkdir(exist_ok=True, parents=True)
        np.savez_compressed(
            args.out / "weights.npz",
            selected=models[pick],
            neural_loss_matched=models[same],
            all=np.array(models),
        )
        rec = dict(
            n=n,
            validation_n=len(vy),
            selected=pick,
            neural_loss_matched=same,
            selection="validation top-1, then minimum cross entropy",
            trials=trials,
        )
        (args.out / "fit.json").write_text(json.dumps(rec, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "work", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    with threadpool_limits(limits=2):
        fit(p.parse_args())
