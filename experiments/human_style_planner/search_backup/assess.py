"""Select validation checkpoints, then compare fixed policies on exact official moves."""

from pathlib import Path
import argparse
import csv
import json
import sys

import numpy as np
import torch

from models import TreePolicy, classical_features, floor_score
from train_tree import arrays, predict, summarize

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cross_lookahead"))
from experiment import interval


def make_scores(kind, folder, device):
    if kind == "boosted":
        from train_tree import cb
        import joblib

        estimator = joblib.load(folder / "boosted.joblib")
        from boosted import calibrated

        alpha = json.loads((folder / "boosted.json").read_text())["selected"]["alpha"]

        def fn(x):
            v = cb(x, 3)
            return calibrated(estimator, v, alpha)

        return fn
    if kind == "prior":
        return lambda x: floor_score(torch.tensor(x)).numpy()
    if kind.startswith("classical"):
        dep = int(kind[-1])
        k = {1: 5, 2: 10, 3: 18}[dep]
        weights = np.array(
            json.loads((folder / f"classical_d{dep}.json").read_text())["w"]
        )

        def fn(x):
            return np.concatenate(
                [
                    classical_features(torch.tensor(x[i : i + 240, ..., :k])).numpy()
                    @ weights
                    for i in range(0, len(x), 240)
                ]
            )

        return fn
    dat = torch.load(folder / f"{kind}.pt", map_location="cpu", weights_only=True)
    model = TreePolicy(dat["kind"], dat["width"], dat["depth"]).to(device)
    model.load_state_dict(dat["state"])
    model.eval()
    return lambda x: predict(model, x, device)


def selected(folder):
    groups = {}
    for path in folder.glob("*_s*.json"):
        info = json.loads(path.read_text())
        group = info["kind"]
        score = min(r["loss"] for r in info["epochs"])
        if group not in groups or groups[group][0] > score:
            groups[group] = (score, path.stem)
    return {k: v[1] for k, v in groups.items()}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", default=HERE / "results", type=Path)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    torch.set_num_threads(2)
    arch = selected(a.out)
    policies = {name: make_scores(val, a.out, a.device) for name, val in arch.items()}
    if "tree" not in policies:
        raise ValueError("Finish graph training before evaluating.")
    for kind in ["classical1", "classical2", "classical3", "prior"] + (
        ["boosted"] if (a.out / "boosted.json").exists() else []
    ):
        policies[kind] = make_scores(kind, a.out, a.device)
    for depth in (1, 2):
        filename = f"tree_d{depth}_w12_s718"
        if (a.out / f"{filename}.pt").exists():
            policies[f"tree_depth{depth}"] = make_scores(filename, a.out, a.device)
    x, y = arrays(a.cache, "large")
    raw = np.load(a.cache / "large_meta.npz")
    comp = json.loads((a.cache / "large_rows.json").read_text())
    ci = np.unique([r["competition"] for r in comp], return_inverse=True)[1]
    old_rows = list(
        csv.DictReader((HERE.parent / "cross_lookahead/results/per_start.csv").open())
    )
    assert [r["id"] for r in old_rows] == [r["id"] for r in comp]
    hits = {}
    results = {}
    hard = raw["d"] >= 8
    for k, fn in policies.items():
        z = fn(x)
        hit = y[np.arange(len(y)), z.argmax(1)].astype(int)
        hits[k] = hit
        results[k] = dict(
            **summarize(z, y), hard=float(hit[hard].mean()), correct=int(hit.sum())
        )
        print(k, results[k], flush=True)
    hits["earlier_graph"] = np.array([int(r["typed_graph"]) for r in old_rows])
    compare = {k: interval(hits["tree"] - v, ci) for k, v in hits.items()}
    (a.out / "summary.json").write_text(
        json.dumps(
            dict(
                n=len(y),
                competitions=int(ci.max() + 1),
                hard=int(hard.sum()),
                selected=arch,
                models=results,
                paired=compare,
            ),
            indent=2,
        )
        + "\n"
    )
    with (a.out / "per_start.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["id", "competition", "distance", *hits])
        for i, r in enumerate(comp):
            w.writerow(
                [
                    r["id"],
                    r["competition"],
                    int(raw["d"][i]),
                    *[v[i] for v in hits.values()],
                ]
            )


if __name__ == "__main__":
    main()
