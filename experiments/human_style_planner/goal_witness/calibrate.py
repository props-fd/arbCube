"""Apply the same goal-distance regression and validation procedure to each frozen ranker."""

import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
import joblib

HERE = Path(__file__).resolve().parent
SPLITS = ("train", "validation", "large", "official")


def metrics(d, p):
    picked = d[np.arange(len(d)), p].astype(int)
    regret = picked - d.min(1)
    return dict(
        shortest=float((regret == 0).mean()),
        mean_length=float(picked.mean()),
        regret=float(regret.mean()),
    )


def cluster(hit, groups):
    _, i = np.unique(groups, return_inverse=True)
    nums = np.bincount(i, weights=hit)
    denom = np.bincount(i)
    rng = np.random.default_rng(5692)
    dist = []
    for _ in range(50):
        b = rng.integers(0, len(nums), (100, len(nums)))
        dist.extend(nums[b].sum(1) / denom[b].sum(1))
    return dict(delta=float(hit.mean()), ci=np.quantile(dist, [0.025, 0.975]).tolist())


def main(a):
    archive = {s: np.load(a.goals / f"{s}.npz") for s in SPLITS}
    data = {s: np.load(a.cache / f"{s}-features.npz") for s in SPLITS}
    d = {s: v["d"] for s, v in archive.items()}
    chosen = {}
    preds = {s: {} for s in SPLITS[1:]}
    fitted = {}
    for k in data["train"].files:
        x = data["train"][k]
        val = data["validation"][k]
        families = {
            "ridge": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
            "small_tree": HistGradientBoostingRegressor(
                max_iter=110,
                max_leaf_nodes=7,
                l2_regularization=2,
                random_state=721,
                early_stopping=False,
            ),
            "medium_tree": HistGradientBoostingRegressor(
                max_iter=170,
                max_leaf_nodes=23,
                l2_regularization=2,
                random_state=721,
                early_stopping=False,
            ),
        }
        cand = {}
        for name, reg in families.items():
            reg.fit(x, d["train"].ravel())
            continuous = reg.predict(val).reshape(d["validation"].shape)
            pred = continuous.argmin(1)
            cand[name] = metrics(d["validation"], pred)
            cand[name]["mse"] = float(((continuous - d["validation"]) ** 2).mean())
        best = min(
            cand,
            key=lambda l: (-cand[l]["shortest"], cand[l]["regret"], cand[l]["mse"]),
        )
        chosen[k] = dict(selected=best, validation=cand)
        fitted[k] = families[best]
        for s in preds:
            arr = families[best].predict(data[s][k]).reshape(d[s].shape)
            preds[s][k] = arr.argmin(1)
        print(k, best, cand[best], flush=True)
    a.out.mkdir(exist_ok=True, parents=True)
    out = {"selection": chosen, "splits": {}}
    for s, t in preds.items():
        g = d[s]
        minimum = g.min(1)
        t["fixed_goal"] = np.zeros(len(g), int)
        t["oracle"] = g.argmin(1)
        groups = archive[s]["competitions"]
        hits = {
            k: (g[np.arange(len(g)), p] == minimum).astype(float) for k, p in t.items()
        }
        out["splits"][s] = dict(
            n=len(g),
            competitions=len(set(groups)),
            metrics={k: metrics(g, p) for k, p in t.items()},
            graph_minus={
                k: cluster(hits["graph"] - h, groups)
                for k, h in hits.items()
                if k != "graph"
            },
        )
        np.savez_compressed(
            a.out / f"{s}_choices.npz",
            ids=archive[s]["ids"],
            competitions=groups,
            d=g,
            **t,
        )
    (a.out / "goal_selection.json").write_text(json.dumps(out, indent=2) + "\n")
    joblib.dump(fitted, a.out / "calibrators.joblib", compress=3)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--goals", type=Path, required=True)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    with threadpool_limits(limits=2):
        main(p.parse_args())
