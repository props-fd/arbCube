"""Evaluate selected checkpoints and paired competition-level intervals."""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch

from learner import Ranker, HERE
from classical_witness import select_classical, heuristic, raw_bounds, geometry


def load_models(out):
    meta = {}
    for f in out.glob("*.json"):
        d = json.loads(f.read_text())
        if "validation" not in d or "model" not in d:
            continue
        k = d["model"]
        loss = min(v[0] for v in d["validation"])
        if k not in meta or loss < meta[k][0]:
            meta[k] = (loss, f.stem)
    models = {}
    for k, (_, stem) in meta.items():
        ck = torch.load(out / (stem + ".pt"), weights_only=True, map_location="cpu")
        net = Ranker(ck["mode"], ck["width"])
        net.load_state_dict(ck["state"])
        models[k] = net.eval()
    return models, {k: v[1] for k, v in meta.items()}


def graph_scores(m, x):
    with torch.inference_mode():
        return torch.cat([m(v) for v in torch.as_tensor(x).split(64)]).numpy()


def cluster(x, inv, groups=5000):
    u = int(inv.max()) + 1
    g = np.bincount(inv)
    v = np.bincount(inv, weights=x)
    rng = np.random.default_rng(191)
    a = []
    for _ in range(groups // 100):
        draws = rng.integers(0, u, (100, u))
        a.extend(v[draws].sum(1) / g[draws].sum(1))
    return {"delta": float(x.mean()), "ci": np.quantile(a, [0.025, 0.975]).tolist()}


def main(a):
    torch.set_num_threads(2)
    vx = np.load(a.cache / "validation-x.npy")
    vy = np.load(a.cache / "validation-labels.npz")["y"]
    classical = select_classical(vx, vy)
    nets, chosen = load_models(a.out)
    x = np.load(a.cache / "extra-x.npy")
    truth = np.load(a.cache / "extra-labels.npz")
    y, d = truth["y"], truth["d"]
    metadata = np.load(a.cache / "meta.npz")
    comp = metadata["competitions"]
    ids = metadata["ids"]
    _, inv = np.unique(comp, return_inverse=True)
    logits = {
        "classical": heuristic(raw_bounds(x), classical["weight"], classical["beta"]),
        "linear_classical": geometry(x) @ np.array(classical["linear_weights"]),
    }
    for k, m in nets.items():
        logits[k] = graph_scores(m, x)
    if (a.out / "trees.joblib").exists() and (a.out / "trees_fit.json").exists():
        import joblib
        from pattern_trees import score_tree

        logits["boosted_trees"] = score_tree(joblib.load(a.out / "trees.joblib"), x)
        tree = joblib.load(a.out / "trees.joblib")
        val_tree = score_tree(tree, vx)
        val_classic = geometry(vx) @ np.array(classical["linear_weights"])
        from scipy.special import logsumexp

        val_loss = []
        for weight in (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5):
            scores = val_classic + weight * val_tree
            logp = scores - logsumexp(scores, 1, keepdims=True)
            val_loss.append(
                float(-(vy / vy.sum(1, keepdims=True) * logp).sum(1).mean())
            )
        grid = (0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5)
        w = grid[np.argmin(val_loss)]
        logits["boosted_plus_classic"] = (
            logits["linear_classical"] + w * logits["boosted_trees"]
        )
        classical["tree_residual"] = dict(weight=w, grid=grid, validation_nll=val_loss)
    hits = {k: y[np.arange(len(y)), v.argmax(1)].astype(int) for k, v in logits.items()}
    stats = {
        k: {
            "accuracy": float(v.mean()),
            "hard": float(v[d >= 8].mean()),
            "correct": int(v.sum()),
        }
        for k, v in hits.items()
    }
    prev = list(
        csv.DictReader((HERE.parent / "cross_lookahead/results/per_start.csv").open())
    )
    assert list(ids) == [r["id"] for r in prev]
    for k in ("tuned_pdb", "flat_mlp", "shared_mlp", "typed_graph"):
        hits["previous_" + k] = np.array([int(r[k]) for r in prev])
    paired = {
        k: cluster(hits["graph"] - v, inv) for k, v in hits.items() if k != "graph"
    }
    validation_choice = {}
    for k in chosen:
        sweep = []
        for f in a.out.glob(k + "_*.json"):
            rd = json.loads(f.read_text())
            if "validation" in rd:
                sweep.append(
                    {
                        "file": f.name,
                        "width": rd["width"],
                        "objective": min(r[0] for r in rd["validation"]),
                        "epoch": rd["selected_epoch"],
                    }
                )
        validation_choice[k] = sweep
    hard = {}
    for tag, cond in [
        ("distance8plus", d >= 8),
        ("distance9plus", d >= 9),
        ("distance7minus", d <= 7),
    ]:
        _, subinv = np.unique(comp[cond], return_inverse=True)
        hard[tag] = dict(
            n=int(cond.sum()),
            accuracy={k: float(v[cond].mean()) for k, v in hits.items()},
            paired={
                k: cluster((hits["graph"] - v)[cond], subinv)
                for k, v in hits.items()
                if k != "graph"
            },
        )
    result = dict(
        slices=hard,
        validation_choice=validation_choice,
        n=len(d),
        competitions=len(set(comp)),
        hard=int(sum(d >= 8)),
        classical=classical,
        selected=chosen,
        metrics=stats,
        paired=paired,
    )
    with (a.out / "per_start.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["id", "competition", "depth", *hits])
        w.writerows(zip(ids, comp, d, *hits.values()))
    (a.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(stats, paired, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--cache", type=Path, required=True)
    main(p.parse_args())
