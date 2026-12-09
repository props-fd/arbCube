"""Score trained state-value models after all legal first turns on three exact panels."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import joblib
from observations import HERE, ROOT, TRANS
from value_observations import state_observations, tables
from values import ValueNet

sys.path.insert(0, str(ROOT / "pattern_witness"))
from score import cluster


def net_scores(model, x):
    with torch.inference_mode():
        rows = []
        for sub in torch.as_tensor(x).split(768):
            log = model(sub).softmax(-1)
            gap = log @ torch.arange(7, dtype=torch.float32)
            rows.append(sub[:, 27:].amax(1) + gap)
        return torch.cat(rows).numpy()


def main(a):
    torch.set_num_threads(2)
    tabs = tables()
    models = {}
    for p in a.out.glob("v_*.json"):
        d = json.loads(p.read_text())
        best = min(v[0] for v in d["validation"])
        k = d["kind"]
        if k in models and models[k][0] < best:
            continue
        data = torch.load(p.with_suffix(".pt"), weights_only=True, map_location="cpu")
        net = ValueNet(k, d["width"])
        net.load_state_dict(data["state"])
        models[k] = (best, net.eval())
    report = {}
    xs = []
    ds = []
    for n in ["train", "additional", "value-extra"]:
        x = np.load(a.cache / f"v-{n}.npy")
        d = np.load(
            a.cache / "value-extra.npz"
            if n == "value-extra"
            else a.labels / f"{n}-labels.npz"
        )["d"]
        xs.append(x)
        ds.append(d)
    x_train = np.concatenate(xs)
    y_train = np.concatenate(ds) - x_train[:, 27:].max(1)
    tree = HistGradientBoostingRegressor(
        max_iter=150,
        max_leaf_nodes=31,
        random_state=116,
        l2_regularization=3,
        early_stopping=False,
    )
    p = a.out / "value_tree.joblib"
    if p.exists():
        tree = joblib.load(p)
    else:
        tree.fit(x_train, y_train)
        joblib.dump(tree, p, compress=3)
    for k in ["validation", "extra", "fresh", "official"]:
        ar = np.load((a.cache if k == "fresh" else a.labels) / f"{k}-labels.npz")
        s = ar["s"]
        y = ar["y"]
        after = TRANS[np.arange(6), np.arange(18)[:, None], s[:, None, :]].reshape(
            -1, 6
        )
        x = state_observations(after, tabs)
        pred = {
            m: net_scores(net, x).reshape(len(s), 18).argmin(1)
            for m, (_, net) in models.items()
        }
        lower = x[:, 27:].max(1)
        mean = x[:, 27:].mean(1)
        if k == "validation":
            ws = (0, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2, 10)
            w = max(
                ws,
                key=lambda w: y[
                    np.arange(len(y)), (lower + w * mean).reshape(len(s), 18).argmin(1)
                ].mean(),
            )
        pred["small_rule"] = (lower + w * mean).reshape(len(s), 18).argmin(1)
        pred["trees"] = (lower + tree.predict(x)).reshape(len(s), 18).argmin(1)
        groups = (
            np.load(a.labels / "meta.npz")["competitions"]
            if k == "extra"
            else np.arange(len(s))
        )
        _, inv = np.unique(groups, return_inverse=True)
        hits = {m: y[np.arange(len(y)), pr].astype(int) for m, pr in pred.items()}
        paired = (
            {
                m: cluster(hits["v_graph"] - hh, inv)
                for m, hh in hits.items()
                if m != "v_graph"
            }
            if "v_graph" in hits
            else {}
        )
        report[k] = dict(
            n=len(s),
            accuracy={m: float(h.mean()) for m, h in hits.items()},
            graph_minus=paired,
        )
        print(k, report[k]["accuracy"], flush=True)
        np.savez_compressed(a.out / f"value_{k}_rows.npz", **pred)
    (a.out / "values.json").write_text(
        json.dumps(
            dict(panels=report, rule_weight=w, training_pool=len(x_train)), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    with threadpool_limits(limits=2):
        main(p.parse_args())
