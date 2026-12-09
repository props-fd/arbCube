"""Boost a hand-planning logit with raw 2-ply distances, symmetric bound summaries and action context."""

from baseline import load, hand, measure
from pathlib import Path
import numpy as np
import json
from joblib import dump
from threadpoolctl import threadpool_limits
from sklearn.ensemble import HistGradientBoostingClassifier
from scipy.special import softmax


def features(A):
    m = A[..., 0] != 255
    a = A.astype("f4")
    h = a.max(-1)
    avg = a.mean(-1)
    stats = []
    for w in (0, 0.15, 0.65, 1.0):
        z = h + w * avg
        r = z[:, :, 0]
        l = z[:, :, 1:].min(-1)
        for s in (r, l, np.maximum(r, l + 1.5)):
            v = np.where(m[:, :, 0], s, 1e4)
            stats.extend((s, s - v.min(1, keepdims=True)))
    for j in range(6):
        stats.extend((h[:, :, j + 1], avg[:, :, j + 1]))
    ranked = np.sort(np.where(m[:, :, 1:], h[:, :, 1:], 255), axis=-1)
    stats.extend(ranked.transpose(2, 0, 1))
    detail = np.concatenate(
        (a[:, :, 0], a[:, :, 1:].min(2), a[:, :, 1:].mean(2), np.stack(stats, -1)),
        axis=-1,
    )
    return detail, m[:, :, 0]


def go():
    root = Path("data2")
    out = Path("classical")
    a, y = load(root, "validation")
    f, l = features(a)
    tr, ty = load(root, "train")
    tf, tl = features(tr)
    handp = hand(a, (0.65, 1.5, 0))
    vh = handp
    candidates = []
    with threadpool_limits(3):
        for leaves in (31, 95):
            model = HistGradientBoostingClassifier(
                max_leaf_nodes=leaves,
                max_iter=240,
                learning_rate=0.10,
                early_stopping=False,
                random_state=5931,
            )
            model.fit(tf[tl], ty[tl])
            p = np.zeros(l.shape)
            p[l] = model.decision_function(f[l])
            for w in (0.2, 0.55, 1.0, 2.0, 5.0, 100):
                scores = np.where(l, p * w + vh, -10000)
                acc = measure(scores, y)
                if not candidates or acc > max(c["validation"] for c in candidates):
                    best = (model, w)
                candidates.append(dict(leaves=leaves, weight=w, validation=acc))
            print(
                "candidate",
                leaves,
                max(c["validation"] for c in candidates),
                flush=True,
            )
    tx, test_y = load(root, "test")
    v, legal = features(tx)
    raw = np.zeros(legal.shape)
    raw[legal] = best[0].decision_function(v[legal])
    testscore = np.where(legal, raw * best[1] + hand(tx, (0.65, 1.5, 0)), -10000)
    summary = dict(
        candidates=candidates,
        best=max(candidates, key=lambda c: c["validation"]),
        test_correct=int(test_y[np.arange(len(test_y)), testscore.argmax(1)].sum()),
        test_accuracy=measure(testscore, test_y),
    )
    np.save(out / "boost2_scores.npy", testscore.astype("f4"))
    dump(best[0], out / "boost2.joblib", compress=3)
    (out / "boost2.json").write_text(json.dumps(summary, indent=2))
    print(summary["test_accuracy"], flush=True)


if __name__ == "__main__":
    go()
