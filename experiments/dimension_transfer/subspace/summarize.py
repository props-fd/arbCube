"""Summarize solve, distance-matching and subgroup controls without loading a neural model."""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def wilson(wins, n):
    z = 1.959963984540054
    p = wins / n
    mid = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, mid - radius), min(1.0, mid + radius)]


def interval(x):
    return np.quantile(x, [0.025, 0.975]).tolist()


def summary(folder):
    rows = [json.loads(s) for s in (folder / "cases.jsonl").read_text().splitlines()]
    meta = json.loads((folder / "metadata.json").read_text())
    if len(rows) != 2 * meta["per_cell"] * len(meta["qtm_distances"]):
        raise ValueError("Incomplete case suite")
    assert len(set(r["endpoint_sha256"] for r in rows)) == len(rows)
    rng = np.random.default_rng(97041)
    cells = []
    effects = []
    for d in meta["qtm_distances"]:
        for w in meta["widths"]:
            by_kind = {}
            boot = {}
            for kind in ("embedded", "coupled"):
                subset = [r for r in rows if r["stratum"] == kind and r["exact_qtm"] == d]
                n = len(subset)
                indices = rng.integers(n, size=(10000, n))
                metrics = {}
                wins = {}
                simulated = {}
                for model in ("gnn", "random", "stickers"):
                    paths = [r["solutions"][f"{model}/{w}"] for r in subset]
                    ok = np.array([p is not None for p in paths], float)
                    length = [len(p["ids"]) for p in paths if p is not None]
                    wins[model] = ok
                    simulated[model] = ok[indices].mean(1)
                    m = sum(int(v) for v in ok)
                    metrics[model] = {
                        "solved": m,
                        "n": n,
                        "rate": m / n,
                        "wilson95": wilson(m, n),
                        "shortest_solutions": int(sum(l == d for l in length)),
                        "mean_solution_length": float(np.mean(length)) if length else None,
                        "mean_initial_mass_on_XYZ": float(
                            np.mean([r["initial_embedded_action_mass"][model] for r in subset])
                        ),
                    }
                pair = wins["gnn"] - wins["stickers"]
                metrics["gnn_minus_stickers"] = {
                    "rate_delta": float(pair.mean()),
                    "ci95": interval(simulated["gnn"] - simulated["stickers"]),
                    "gnn_only": int((pair > 0).sum()),
                    "stickers_only": int((pair < 0).sum()),
                }
                cells.append(
                    {
                        "distance": d,
                        "width": w,
                        "stratum": kind,
                        "models": metrics,
                        "mean_misplaced_stickers": float(
                            np.mean([r["misplaced_stickers"] for r in subset])
                        ),
                    }
                )
                by_kind[kind] = wins
                boot[kind] = simulated
            deltas = {}
            for model in ("gnn", "random", "stickers"):
                raw = by_kind["coupled"][model].mean() - by_kind["embedded"][model].mean()
                delta = boot["coupled"][model] - boot["embedded"][model]
                deltas[model] = {"coupled_minus_embedded": float(raw), "ci95": interval(delta)}
            dd = (
                boot["coupled"]["gnn"]
                - boot["coupled"]["stickers"]
                - boot["embedded"]["gnn"]
                + boot["embedded"]["stickers"]
            )
            effects.append(
                {
                    "distance": d,
                    "width": w,
                    "difference": deltas,
                    "difference_in_gnn_minus_stickers": {
                        "estimate": deltas["gnn"]["coupled_minus_embedded"]
                        - deltas["stickers"]["coupled_minus_embedded"],
                        "ci95": interval(dd),
                    },
                }
            )
    # Choose first-in-sampling-order deepest coupled state solved by the wider frozen GNN.
    key = f"gnn/{max(meta['widths'])}"
    hits = [r for r in rows if r["stratum"] == "coupled" and r["solutions"][key] is not None]
    ex = max(hits, key=lambda r: r["exact_qtm"])
    result = {
        "cells": cells,
        "effects": effects,
        "example": {
            "move_legend": "X+[Y>-Z] selects positive X layer and rotates positive Y toward negative Z by 90 degrees.",
            "policy": key,
            **{
                k: ex[k]
                for k in ("exact_qtm", "endpoint_sha256", "scramble", "scramble_ids", "axis_witnesses")
            },
            "solution": ex["solutions"][key],
        },
        "intervals": "95% Wilson rates; 10000-resample paired-within/independent-across-strata percentile intervals, seed 97041.",
    }
    (folder / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "results")
    args = p.parse_args()
    for r in summary(args.out)["cells"]:
        print(
            r["distance"],
            r["width"],
            r["stratum"],
            [(m, r["models"][m]["solved"]) for m in ("gnn", "stickers", "random")],
        )
