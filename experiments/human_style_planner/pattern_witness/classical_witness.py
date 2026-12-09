"""Tune classical aggregate pattern distances and calibrate a linear move scorer."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def geometry(x):
    a = x.astype(np.float32)
    first = a[:, :, 0]
    next_ = a[:, :, 1:]

    def summarize(v):
        return [
            np.amax(v, -1),
            np.mean(v, -1),
            np.sort(v, axis=-1)[..., -2],
            np.std(v, -1),
            np.mean(v == np.amax(v, -1, keepdims=True), -1),
        ]

    a1 = summarize(first)
    a2 = summarize(next_)
    features = [*a1]
    for z in [
        a2[0],
        a2[1],
        a2[0] + 0.25 * a2[1],
        a2[0] + 0.75 * a2[1],
        a2[0] + 0.25 * a2[1] - 0.05 * a2[3],
    ]:
        sorted_scores = np.sort(z, axis=-1)
        features.extend(
            [
                sorted_scores[..., 0],
                sorted_scores[..., 1],
                sorted_scores[..., 3],
                np.mean(z, axis=-1),
            ]
        )
    features.extend(
        [
            np.mean(next_ < first[:, :, None], (-1, -2)),
            np.mean(np.all(next_ <= first[:, :, None], -1), -1),
        ]
    )
    return np.stack(features, -1).astype(np.float32)


def raw_bounds(x):
    first = x[:, :, 0]
    second = x[:, :, 1:]
    return first.max(-1), first.mean(-1), second.max(-1), second.mean(-1)


def heuristic(prior, w, blend):
    a, b, c, d = prior
    return -np.min(c + w * d, -1) - blend * (a + w * b)


def select_classical(x, y):
    raw = raw_bounds(x)
    trials = []
    for w in (0, 0.03, 0.1, 0.25, 0.5, 1.0, 2.0):
        for beta in (0, 0.1, 0.25, 0.5, 1.0):
            z = heuristic(raw, w, beta)
            acc = y[np.arange(len(y)), np.argmax(z, 1)].mean()
            trials.append((float(acc), w, beta))
    best = max(trials, key=lambda t: t[0])
    feats = geometry(x)
    first = np.arange(2700)
    valid = np.arange(2700, len(y))

    def fit(feat, label, reg):
        g = feat - feat.mean(1, keepdims=True)
        scale = np.sqrt(np.mean(g * g, (0, 1))).clip(0.02)
        g = g.astype(np.float64) / scale
        target = label / label.sum(1, keepdims=True)

        def fn(p):
            log = g @ p
            log -= logsumexp(log, 1, keepdims=True)
            return -np.mean(np.sum(target * log, 1)) + 0.5 * reg * np.sum(p * p), (
                (np.exp(log) - target)[:, :, None] * g
            ).sum(1).mean(0) + reg * p

        opt = minimize(
            fn,
            np.zeros(g.shape[-1]),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 70},
        )
        return opt.x / scale

    results = []
    for reg in (0.0001, 0.001, 0.01, 0.1):
        ws = fit(feats[first], y[first], reg)
        z = feats[valid] @ ws
        z -= logsumexp(z, 1, keepdims=True)
        loss = -np.mean(np.sum((y[valid] / y[valid].sum(1, keepdims=True)) * z, 1))
        results.append((float(loss), reg))
    chosen = min(results)
    return dict(
        weight=best[1],
        beta=best[2],
        val_accuracy=best[0],
        grid=trials,
        linear_weights=fit(feats, y, chosen[1]).tolist(),
        linear_trials=results,
    )
