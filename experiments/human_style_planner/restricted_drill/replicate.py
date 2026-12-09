"""Repeat the train/validation-selected widths; freeze epochs by validation for each fresh seed."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from train import HERE, unpack, fit_one, Rank
from evaluate import interval


def fit(a):
    x, v = [unpack(np.load(a.cache / f"{k}.npz")) for k in ("train", "validation")]
    c = json.loads((a.out / "frozen.json").read_text())
    dest = a.out / "replication"
    dest.mkdir(exist_ok=True)
    for k in a.models:
        s = torch.load(a.out / f"{c[k]}.pt", map_location="cpu", weights_only=True)
        for seed in a.seeds:
            fit_one(x, v, k, s["width"], s["layers"], 11, seed, a.device, dest)


def get(path, x):
    s = torch.load(path, weights_only=True, map_location="cpu")
    model = Rank(s["kind"], s["width"], s["layers"])
    model.load_state_dict(s["params"])
    model.eval()
    with torch.inference_mode():
        return torch.cat(
            [
                model(torch.as_tensor(chunk))
                for chunk in np.array_split(x, (len(x) + 511) // 512)
            ]
        ).numpy()


def evaluate(a):
    z = np.load(a.cache / "test.npz")
    x, y = unpack(z)
    id = np.arange(len(y))
    n = len(z["board"])
    selected = json.loads((a.out / "frozen.json").read_text())
    destination = a.out / "replication"
    methods = ("graph", "shared", "rewired")
    outputs = {}
    report = {"seeds": {}, "pooled": {}}
    evaluated = [931, *a.seeds]
    for seed in evaluated:
        hits = {}
        for k in methods:
            path = (
                a.out / f"{selected[k]}.pt"
                if seed == 931
                else destination / (selected[k].replace("_931", f"_{seed}") + ".pt")
            )
            scores = get(path, x)
            outputs[k, seed] = scores
            hits[k] = y[id, scores.argmax(1)].reshape(n, 4).astype(int)
        report["seeds"][seed] = {
            "accuracy": {k: float(v.mean()) for k, v in hits.items()},
            "graph_minus": {
                k: interval(hits["graph"] - v) for k, v in hits.items() if k != "graph"
            },
        }
    std = {
        k: np.std([report["seeds"][q]["accuracy"][k] for q in evaluated], ddof=1).item()
        for k in methods
    }
    ensemble = {
        k: y[id, np.mean([outputs[k, s] for s in evaluated], 0).argmax(1)]
        .reshape(n, 4)
        .astype(int)
        for k in methods
    }
    mean_hits = {
        k: np.mean([y[id, outputs[k, s].argmax(1)].reshape(n, 4) for s in evaluated], 0)
        for k in methods
    }
    report["pooled"] = {
        "accuracy_seed_sd": std,
        "seed_mean": {k: float(h.mean()) for k, h in mean_hits.items()},
        "mean_per_board_graph_minus": {
            k: interval(mean_hits["graph"] - h)
            for k, h in mean_hits.items()
            if k != "graph"
        },
        "ensemble_accuracy": {k: float(h.mean()) for k, h in ensemble.items()},
        "ensemble_graph_minus": {
            k: interval(ensemble["graph"] - h)
            for k, h in ensemble.items()
            if k != "graph"
        },
    }
    np.savez_compressed(
        destination / "predictions.npz",
        board=z["board"],
        optimal=z["y"],
        **{f"{k}_{s}": v.argmax(1).reshape(n, 4) for (k, s), v in outputs.items()},
    )
    (destination / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--seeds", nargs="+", type=int, default=[1927, 3127])
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", default=2, type=int)
    p.add_argument(
        "--models",
        nargs="+",
        choices=("graph", "rewired", "shared"),
        default=["graph", "rewired", "shared"],
    )
    p.add_argument("--evaluate", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    if a.evaluate:
        evaluate(a)
    else:
        fit(a)
