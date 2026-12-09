"""Paired official-competition and uniformly sampled state comparisons at equal training-pool size."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch


def main(args):
    sys.path.insert(0, str(args.pattern))
    from bank import open_bank, features
    from classical_witness import geometry
    from score import graph_scores, cluster
    from learner import Ranker

    torch.set_num_threads(2)
    frozen = args.pattern / "results"
    chosen = json.loads((frozen / "summary.json").read_text())["selected"]["graph"]
    state = torch.load(frozen / f"{chosen}.pt", weights_only=True, map_location="cpu")
    model = Ranker(state["mode"], state["width"])
    model.load_state_dict(state["state"])
    model.eval()
    weights = dict(np.load(args.out / "weights.npz"))
    meta = dict(np.load(args.cache / "meta.npz"))
    mini = [
        json.loads(r)
        for r in (args.pattern.parent / "data/wca_benchmark.jsonl")
        .read_text()
        .splitlines()
    ]
    uniform = dict(np.load(frozen / "uniform_rows.npz"))
    checked = csv.DictReader((frozen / "per_start.csv").open())
    reported = {r["id"]: int(r["graph"]) for r in checked}
    result = dict(selected_graph=chosen, panels={})
    for key in ("extra", "official", "uniform"):
        if key == "uniform":
            s, y, depth = [uniform[k] for k in ("states", "labels", "depth")]
            raw = features(open_bank(args.cache), s)
            g = np.concatenate([geometry(chunk) for chunk in np.array_split(raw, 16)])
            graph_move = uniform["graph"].astype(int)
            # Compare the distributed file to the previously selected checkpoint using a fixed sample.
            np.testing.assert_array_equal(
                graph_move[:100], graph_scores(model, raw[:100]).argmax(1)
            )
            ids = np.array([f"uniform-560027-{i}" for i in range(len(s))])
            groups = ids
        else:
            s, y, depth = [
                np.load(args.cache / f"{key}-labels.npz")[k] for k in ("s", "y", "d")
            ]
            g = np.load(args.work / f"{key}-geometry.npy", mmap_mode="r")
            raw = np.load(args.cache / f"{key}-x.npy", mmap_mode="r")
            graph_move = graph_scores(model, np.asarray(raw).copy()).argmax(1)
            if key == "extra":
                ids, groups = meta["ids"], meta["competitions"]
            else:
                ids = np.array([r["id"] for r in mini])
                groups = np.array([r["competition_id"] for r in mini])
        row = np.arange(len(y))
        actions = {
            name: (g @ weights[name]).argmax(1)
            for name in ("selected", "neural_loss_matched")
        }
        actions["graph"] = graph_move
        hits = {k: y[row, m].astype(int) for k, m in actions.items()}
        if key == "extra":
            np.testing.assert_array_equal(hits["graph"], [reported[t] for t in ids])
        panel = {}
        for slice_name, subset in [
            ("all", depth >= 0),
            ("distance8plus", depth >= 8),
            ("distance9plus", depth >= 9),
        ]:
            _, inverse = np.unique(groups[subset], return_inverse=True)
            h = {k: v[subset] for k, v in hits.items()}
            panel[slice_name] = dict(
                n=int(subset.sum()),
                groups=int(inverse.max() + 1),
                cluster_by="state" if key == "uniform" else "competition",
                correct={k: int(v.sum()) for k, v in h.items()},
                graph_minus={
                    k: cluster(h["graph"] - v, inverse)
                    for k, v in h.items()
                    if k != "graph"
                },
            )
        result["panels"][key] = panel
        np.savez_compressed(
            args.out / f"rows-{key}.npz",
            states=s,
            ids=ids,
            groups=groups,
            depth=depth,
            optimal_moves=y,
            **actions,
        )
        print(key, panel["all"], flush=True)
    (args.out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("cache", "work", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--pattern", type=Path, default=Path(__file__).resolve().parent.parent
    )
    main(p.parse_args())
