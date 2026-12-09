"""Measure next-move ranking on an independent larger sample of WCA competition scrambles."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from engine import HERE, build, from_moves
from prepare import label
from evaluate import lookup, success, table_score


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    torch.set_num_threads(2)
    # Skip competing experiments' 240 test starts, along with every fitting/validation state.
    forbidden = set()
    for split in ["train", "validation", "official"]:
        forbidden.update(s.tobytes() for s in np.load(a.cache / f"{split}.npz")["s"])
    records = []
    states = []
    for line in (HERE.parent / "data/wca_pretraining.jsonl").read_text().splitlines():
        row = json.loads(line)
        state = from_moves(row["scramble_moves"])
        if state.tobytes() in forbidden:
            continue
        forbidden.add(state.tobytes())
        records.append(row)
        states.append(state)
    raw = label(build(), states)
    x, y, d = raw["x"], raw["y"], raw["d"]
    validation = np.load(a.cache / "validation.npz")
    grid = [0.0, 0.03, 0.1, 0.3, 0.6, 1.0, 2.0, 5.0, 20.0]
    weights = [
        success(table_score(validation["x"], w), validation["y"]).mean() for w in grid
    ]
    methods = {"max_pdb": 0.0, "tuned_pdb": grid[np.argmax(weights)]}
    for method in [
        "flat_mlp",
        "shared_mlp",
        "graph",
        "rewired",
        "typed_graph",
        "typed_rewired",
    ]:
        f = a.out / f"{method}.pt"
        if f.exists():
            methods[method] = torch.load(f, map_location="cpu", weights_only=True)
    metrics = {}
    all_hits = {}
    per = []
    for name, weights in methods.items():
        z = lookup(weights)(x)
        hits = success(z, y)
        all_hits[name] = hits
        metrics[name] = {
            "accuracy": float(hits.mean()),
            "hard_accuracy": float(hits[d >= 8].mean()),
            "correct": int(hits.sum()),
            "top_three": float(
                np.take_along_axis(
                    y, np.argsort(-z, axis=1, kind="stable")[:, :3], axis=1
                )
                .any(1)
                .mean()
            ),
        }
    # Cluster uncertainty by competition. WCA selection includes repeated competitions.
    comps, idx = np.unique([r["competition_id"] for r in records], return_inverse=True)
    sizes = np.bincount(idx)
    rng = np.random.default_rng(882)

    def ci(delta):
        sums = np.bincount(idx, weights=delta)
        ratios = []
        for _ in range(12):
            draw = rng.integers(len(comps), size=(250, len(comps)))
            ratios.extend(sums[draw].sum(1) / sizes[draw].sum(1))
        return {
            "delta": float(delta.mean()),
            "ci": np.quantile(ratios, [0.025, 0.975]).tolist(),
        }

    tests = {}
    for g in ["graph", "typed_graph"]:
        if g in all_hits:
            tests[g] = {
                m: ci(all_hits[g].astype(int) - a.astype(int))
                for m, a in all_hits.items()
                if m != g
            }
    for i, r in enumerate(records):
        row = {
            "id": r["id"],
            "competition_id": r["competition_id"],
            "optimal_distance": int(d[i]),
        }
        row.update({m: bool(v[i]) for m, v in all_hits.items()})
        per.append(row)
    (a.out / "large_official.json").write_text(
        json.dumps(
            {
                "records": len(x),
                "competitions": len(comps),
                "depth8plus": int(sum(d >= 8)),
                "accuracy": metrics,
                "graph_minus": tests,
            },
            indent=2,
        )
        + "\n"
    )
    with (a.out / "large_per_start.csv").open("w") as f:
        import csv

        writer = csv.DictWriter(f, fieldnames=per[0])
        writer.writeheader()
        writer.writerows(per)
    print(len(x), metrics, flush=True)


if __name__ == "__main__":
    main()
