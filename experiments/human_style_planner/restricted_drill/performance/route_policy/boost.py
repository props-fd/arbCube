"""Fit supervised tree controls to all legal candidate actions, including exact child cost targets."""

import argparse, json, sys
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import (
    HistGradientBoostingRegressor,
    HistGradientBoostingClassifier,
)
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits


def fit(a):
    sys.path.insert(0, str(a.macro.resolve()))
    from classical import tree_features, cost_for

    def read(s):
        f = np.load(a.data / (s + ".npz"))
        g = f["g"]
        return f, tree_features(f["x"], g), cost_for(g)[0] == 1

    z, x, v = read("train")
    c = z["child"]
    y = z["y"]
    panels = [read(n) for n in ["validation", "hard_val"]]
    ans = []
    best = float("inf")
    a.out.mkdir(exist_ok=True, parents=True)
    for leaves in [31, 95]:
        for kind in ["cost", "optimal"]:
            cls = (
                HistGradientBoostingRegressor
                if kind == "cost"
                else HistGradientBoostingClassifier
            )
            model = cls(
                max_iter=160,
                max_leaf_nodes=leaves,
                learning_rate=0.12,
                early_stopping=False,
                l2_regularization=0.5,
                random_state=34591,
            )
            model.fit(x[v], c[v] if kind == "cost" else y[v])
            terms = []
            for f, xx, ok in panels:
                logits = np.zeros(ok.shape)
                logits[ok] = (
                    -model.predict(xx[ok])
                    if kind == "cost"
                    else model.decision_function(xx[ok])
                )
                labels = f["y"]
                terms.append(
                    [
                        np.mean(
                            logsumexp(np.where(ok, logits * t, -1e4), axis=1)
                            - (logits * labels * t).sum(1) / labels.sum(1)
                        )
                        for t in [0.5, 1, 2, 4]
                    ]
                )
            avg = np.mean(terms, axis=0)
            choice = int(np.argmin(avg))
            row = {
                "leaves": leaves,
                "kind": kind,
                "temperature": [0.5, 1, 2, 4][choice],
                "validation": float(avg[choice]),
            }
            ans.append(row)
            print(row, flush=True)
            if row["validation"] < best:
                best = row["validation"]
                joblib.dump(model, a.out / "boost.joblib", compress=3)
                selected = row
            (a.out / "selection.json").write_text(
                json.dumps(
                    {
                        "selected": selected,
                        "history": ans,
                        "legal_training_rows": int(v.sum()),
                    },
                    indent=2,
                )
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["data", "macro", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    with threadpool_limits(2):
        fit(p.parse_args())
