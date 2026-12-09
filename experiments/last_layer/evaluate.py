"""Evaluate heuristics on paired, unseen starts with an optimal macro-count A* certificate."""

import argparse
import csv
import gzip
import heapq
import itertools
import json
import sys
from pathlib import Path

import numpy as np

from upstream import UPSTREAM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(UPSTREAM))
from cube import sim


def astar(start, children, lower, secondary):
    """Minimize unit edge count; predictions affect only the order within equal f.

    Each expansion generates all successors. Lower secondary scores win, then
    larger g, then insertion order (state IDs encode BFS order, so never sort by ID).
    Count expanded non-goal states, stopping when the goal is popped.
    """
    counter = itertools.count()
    queue = [(int(lower[start]), float(secondary[start]), 0, next(counter), start)]
    best = {start: 0}
    parent = {}
    expansions = 0
    while queue:
        _, _, neg_g, _, node = heapq.heappop(queue)
        g = -neg_g
        if g != best[node]:
            continue
        if node == 0:
            path = []
            while node != start:
                node, action = parent[node]
                path.append(action)
            return path[::-1], expansions
        expansions += 1
        for action, child_id in enumerate(children[node]):
            child = int(child_id)
            cost = g + 1
            if cost >= best.get(child, float("inf")):
                continue
            parent[child] = (node, action)
            best[child] = cost
            heapq.heappush(
                queue,
                (cost + int(lower[child]), float(secondary[child]), -cost, next(counter), child),
            )
    raise ValueError("goal is unreachable")


def calibrated_distance(corners, edges, target, train):
    """Conditional mean distance from train labels only; unseen pairs use max PDB."""
    key = corners * (int(edges.max()) + 1) + edges
    counts = np.bincount(key[train], minlength=int(key.max()) + 1)
    totals = np.bincount(key[train], weights=target[train], minlength=len(counts))
    fallback = np.maximum(corners, edges)
    return np.where(counts[key] > 0, totals[key] / np.maximum(counts[key], 1), fallback)


def paired_interval(base_expansions, model_expansions):
    """Bootstrap paired starts after averaging model seeds within each start."""
    diffs = np.asarray(base_expansions) - np.mean(model_expansions, axis=0)
    rng = np.random.default_rng(671)
    boot = rng.choice(diffs, size=(4000, len(diffs)), replace=True).mean(axis=1)
    return dict(mean_saved=float(diffs.mean()), ci95=np.quantile(boot, [0.025, 0.975]).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--starts", type=int, default=1024)
    args = parser.parse_args()
    graph = np.load(HERE / "cache/graph.npz")
    predictions = np.load(HERE / "cache/predictions.npz")
    distance = graph["distance"].astype(int)
    states, names, children = graph["states"], graph["names"], graph["children"]
    corner, edge = (graph[k].astype(int) for k in ("corner_distance", "edge_distance"))
    pdb = np.maximum(corner, edge)
    order = np.random.default_rng(224).permutation(len(states))
    training, test = order[: int(0.7 * len(order))], order[int(0.8 * len(order)) :]
    starts = np.random.default_rng(3181).choice(test[test != 0], size=args.starts, replace=False)
    calibrated = calibrated_distance(corner, edge, distance, training)
    models = {"pdb": pdb, "sum_tie": corner + edge, "calibrated": calibrated}
    one_step = 1 + pdb[children].min(axis=1)
    one_step[0] = 0
    models["one_step"] = np.maximum(pdb, one_step)
    models.update(
        {
            f"{name}_{seed}": predictions[f"{name}_{seed}"]
            for name in ("gnn", "nomsg", "direct", "mlp")
            for seed in range(3)
        }
    )
    ranking = np.load(HERE / "cache/ranking.npz")
    models.update({k: ranking[k] for k in ranking.files if k != "pdb1"})
    models["strong_pdb"] = models["one_step"]
    for seed in range(3):
        for kind in ("rank", "rank_nomsg", "rank_cubiemlp", "rank_mse", "rank_flat"):
            models[f"strong_{kind}_{seed}"] = models[f"{kind}_{seed}"]
    summary = {
        "starts": len(starts),
        "start_seed": 3181,
        "split_seed": 224,
        "metrics": {},
        "paired": {},
    }
    out = HERE / "results"
    all_counts = {}
    with gzip.open(out / "search_rows.csv.gz", "wt", newline="") as f:
        rows = csv.writer(f)
        rows.writerow(
            [
                "model",
                "state_id",
                "exact_distance",
                "corner",
                "edge",
                "expansions",
                "face_turns",
                "action_ids",
            ]
        )
        for model, scores in models.items():
            # The goal is observable and should win a tie for all policies.
            scores = scores.astype(float).copy()
            scores[0] = -1e9
            lower = models["one_step"] if model.startswith("strong_") else pdb
            counts, lengths = [], []
            for i in starts:
                path, expanded = astar(int(i), children, lower, scores)
                tokens = " ".join(names[a] for a in path)
                if len(path) != distance[i] or not np.array_equal(
                    sim.apply_alg(states[i], tokens), states[0]
                ):
                    raise AssertionError((model, i, path))
                counts.append(expanded)
                lengths.append(len(tokens.split()))
                rows.writerow(
                    [
                        model,
                        i,
                        distance[i],
                        corner[i],
                        edge[i],
                        expanded,
                        lengths[-1],
                        " ".join(map(str, path)),
                    ]
                )
            counts = np.array(counts)
            all_counts[model] = counts
            summary["metrics"][model] = {
                "mean_expansions": float(counts.mean()),
                "median_expansions": float(np.median(counts)),
                "p90_expansions": float(np.quantile(counts, 0.9)),
                "mean_face_turns": float(np.mean(lengths)),
                "within_budget": {
                    str(b): float((counts <= b).mean()) for b in (5, 10, 25, 50, 100, 250)
                },
                "test_mae": float(
                    np.abs(scores[test[test != 0]] - distance[test[test != 0]]).mean()
                )
                if model not in {"sum_tie"} and not model.startswith("rank")
                else None,
            }
            print(model, summary["metrics"][model]["mean_expansions"], flush=True)
    for base in ("pdb", "sum_tie", "calibrated", "mlp", "nomsg", "direct"):
        base_values = (
            all_counts[base]
            if base in all_counts
            else np.mean([all_counts[f"{base}_{i}"] for i in range(3)], axis=0)
        )
        summary["paired"][base] = paired_interval(
            base_values, [all_counts[f"gnn_{i}"] for i in range(3)]
        )
    for name in ("pdb", "calibrated", "one_step", "gnn", "rank_mse", "rank_flat"):
        keys = [name] if name in all_counts else [f"{name}_{i}" for i in range(3)]
        if all(k in all_counts for k in keys):
            vals = np.mean([all_counts[k] for k in keys], axis=0)
            summary["paired"]["rank_vs_" + name] = paired_interval(
                vals, [all_counts[f"rank_{i}"] for i in range(3)]
            )
    summary["paired"]["strong_rank_vs_strong_pdb"] = paired_interval(
        all_counts["strong_pdb"], [all_counts[f"strong_rank_{i}"] for i in range(3)]
    )
    for kind in ("rank_nomsg", "rank_cubiemlp", "rank_mse", "rank_flat"):
        reference = np.mean([all_counts[f"strong_{kind}_{i}"] for i in range(3)], axis=0)
        summary["paired"]["strong_rank_vs_" + kind] = paired_interval(
            reference, [all_counts[f"strong_rank_{i}"] for i in range(3)]
        )
    (out / "search.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
