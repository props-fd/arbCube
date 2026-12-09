"""Summarize paired full-solve outcomes, preserving dependence across seeds."""

import argparse
import json
from pathlib import Path

import numpy as np

from transfer import HERE, MODES, SEEDS, read_jsonl, write_json


def summarize(out, cases, include_relation=False):
    modes = MODES + (("source_cycled", "random_cycled") if include_relation else ())
    original = {(r["dimension"], r["case"]): r for r in read_jsonl(cases)}
    results = {}
    for d in (4, 5):
        y = np.zeros((len(modes), len(SEEDS), 128))
        mask = np.zeros_like(y, dtype=bool)
        by_case = []
        example = None
        for j, seed in enumerate(SEEDS):
            paths = read_jsonl(out / f"paths_{d}d_seed{seed}.jsonl")
            if include_relation:
                paths.extend(read_jsonl(out / f"relation_{d}d_seed{seed}.jsonl"))
            for r in paths:
                i, k = modes.index(r["mode"]), r["case"] - 1
                assert not mask[i, j, k] and r["seed"] == seed and r["dimension"] == d
                assert all(
                    r[name] == original[d, k + 1][name]
                    for name in ("start", "scramble")
                )
                mask[i, j, k] = True
                y[i, j, k] = r["solution"] is not None
                if r["mode"] == "source" and r["solution"] is not None:
                    by_case.append(r)
        assert mask.all()
        for r in by_case:
            j, k = SEEDS.index(r["seed"]), r["case"] - 1
            inverse = " ".join(
                t[:2] + t[2].swapcase() for t in reversed(r["scramble"].split())
            )
            if r["solution"] != inverse and all(
                not y[modes.index(m), j, k]
                for m in ("random", "source_rewired", "raw", "geometry")
            ):
                example = {
                    name: r[name] for name in ("seed", "case", "scramble", "solution")
                }
                break
        if example is None and by_case:
            example = {
                name: by_case[0][name]
                for name in ("seed", "case", "scramble", "solution")
            }
        rng = np.random.default_rng(230901 + d)
        ix = rng.integers(0, 128, (20000, 128))
        outcomes = {m: y[i] for i, m in enumerate(modes)}
        stats = {}
        pairs = (
            ("source", "random"),
            ("source", "source_rewired"),
            ("random", "random_rewired"),
            ("source", "raw"),
            ("source", "geometry"),
            ("source_rewired", "random_rewired"),
            ("raw", "geometry"),
        )
        contrasts = {f"{a}_minus_{b}": outcomes[a] - outcomes[b] for a, b in pairs}
        contrasts["pretraining_by_graph_interaction"] = (
            outcomes["source"]
            - outcomes["source_rewired"]
            - outcomes["random"]
            + outcomes["random_rewired"]
        )
        if include_relation:
            for name in ("source", "random"):
                contrasts[name + "_minus_" + name + "_cycled"] = (
                    outcomes[name] - outcomes[name + "_cycled"]
                )
            contrasts["pretraining_by_operator_cycle_interaction"] = (
                contrasts["source_minus_source_cycled"]
                - contrasts["random_minus_random_cycled"]
            )
        for name, delta in contrasts.items():
            averaged = delta.mean(axis=0)
            lo, hi = np.quantile(averaged[ix].mean(axis=1), [0.025, 0.975])
            stats[name] = {
                "estimate": float(delta.mean()),
                "low": float(lo),
                "high": float(hi),
                "per_seed": delta.mean(1).tolist(),
            }
        results[d] = {
            "counts": {
                m: y[i].sum(1).astype(int).tolist() for i, m in enumerate(modes)
            },
            "paired": stats,
            "example": example,
            "trials": int(y.size),
            "complete_solutions": int(y.sum()),
        }
    write_json(out / "summary.json", results)
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--cases", type=Path, default=HERE.parent / "cases.jsonl")
    p.add_argument(
        "--include-relation",
        action="store_true",
        help="also summarize the secondary edge-type weight cycle",
    )
    a = p.parse_args()
    print(json.dumps(summarize(a.out, a.cases, a.include_relation), indent=2))
