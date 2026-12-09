"""Report matched, fixed-budget human next-action comparisons with athlete-level uncertainty."""

import argparse
from pathlib import Path
import json
import sys

import numpy as np
import torch
from train import Policy, Data, predict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def paired(a, who):
    ids, inv = np.unique(who, return_inverse=True)
    w = np.random.default_rng(7221).multinomial(
        len(ids), np.ones(len(ids)) / len(ids), size=5000
    )
    sums = np.bincount(inv, weights=a)
    reps = (w @ sums) / (w @ np.bincount(inv))
    return [float(a.mean()), *np.quantile(reps, [0.025, 0.975]).tolist()]


def run(a):
    torch.set_num_threads(2)
    with np.load(ROOT / "graph_memory/results/decision_audit.npz") as z:
        rows = z["rows"]
        novel = z["direct_novel"]
        athlete = z["athlete"]
        previous = z["graph"]
    with np.load(ROOT / "history_tree/results/decision_audit.npz") as z:
        np.testing.assert_array_equal(z["rows"], rows)
        controls = {k: z[k] for k in ("tree_counts", "tree_context")}
    with np.load(ROOT / "mlp_baseline/results/decision_audit.npz") as z:
        np.testing.assert_array_equal(z["rows"], rows)
        for key in ("mlp_ensemble", "graph_ensemble"):
            controls["previous_" + key] = z[key]
    d = Data(a.data, "cpu")
    with np.load(ROOT / "data/human_states.npz") as original:
        np.testing.assert_array_equal(np.flatnonzero(original["split"] == 2), rows)
        np.testing.assert_array_equal(original["move"][rows], d.labels[d.test].numpy())
    chosen = {}
    for info in a.out.glob("*.json"):
        rec = json.loads(info.read_text())
        if "validation" in rec and isinstance(rec["validation"], list):
            m = rec["kind"]
            score = min(u["val_nll"] for u in rec["validation"])
            if m not in chosen or score < chosen[m][0]:
                chosen[m] = (score, info.with_suffix(".pt"))
    if not all(k in chosen for k in ["flat", "local", "graph", "deep", "rewired"]):
        raise ValueError("The five equal-budget fits must finish before evaluation.")
    predictions = {}
    for k, (_, path) in chosen.items():
        record = torch.load(path, map_location="cpu", weights_only=True)
        model = Policy(k, record["width"], d.raw)
        model.load_state_dict(record["weights"])
        logits = predict(model, d, d.test)
        predictions[k] = logits.argmax(1).numpy().astype(np.uint8)
    labels = d.labels[d.test].numpy()
    hits = {m: (v == labels) for m, v in predictions.items()}
    hits.update(controls)
    hits["previous_graph_retrieval"] = previous
    best = min(["graph", "deep"], key=lambda k: chosen[k][0])
    summary = {
        "chosen_by_validation": best,
        "checkpoints": {k: v[1].name for k, v in chosen.items()},
        "slices": {},
    }
    for name, ix in [("all", np.ones(len(rows), bool)), ("direct_unfamiliar", novel)]:
        compared = {
            k: paired(hits[best][ix].astype(float) - v[ix], athlete[ix])
            for k, v in hits.items()
        }
        summary["slices"][name] = dict(
            n=int(ix.sum()),
            accuracy={k: float(v[ix].mean()) for k, v in hits.items()},
            paired=compared,
        )
    (a.out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez_compressed(a.out / "predictions.npz", rows=rows, **predictions)
    print(best, summary["slices"]["all"]["accuracy"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    run(p.parse_args())
