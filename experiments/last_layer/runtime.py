"""Compare cold-per-query CPU search latency of the two one-step-bound A* methods."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from solve import HERE, SOLVED, SearchSpace, astar, sim


def benchmark(graph, out):
    torch.set_num_threads(1)
    data = np.load(graph)
    d, states, names = data["distance"], data["states"], data["names"]
    order = np.random.default_rng(224).permutation(len(d))
    test = order[int(0.8 * len(d)) :]
    # Reuse the search comparison's first 128 starts, deterministically.
    starts = np.random.default_rng(3181).choice(test[test != 0], size=1024, replace=False)[:128]
    spaces = [SearchSpace(names, use_rank=False), SearchSpace(names)]
    records = []
    for rep in range(2):
        for seq, start in enumerate(starts):
            for kind in (0, 1) if (rep + seq) % 2 == 0 else (1, 0):
                space = spaces[kind]
                space.lower, space.ranks = {0: 0}, {0: -np.inf}
                begin = time.perf_counter_ns()
                path, count = astar(space.start_id(states[start]), space, space.lower, space.ranks)
                milliseconds = (time.perf_counter_ns() - begin) / 1e6
                assert len(path) == d[start]
                assert np.array_equal(
                    sim.apply_alg(states[start], " ".join(names[a] for a in path)), SOLVED
                )
                records.append(
                    {
                        "state_id": int(start),
                        "rep": rep,
                        "model": ["symbolic", "rank"][kind],
                        "ms": milliseconds,
                        "expanded": count,
                    }
                )
    metrics = {}
    for k in ("symbolic", "rank"):
        sub = [r for r in records if r["model"] == k]
        time_per_start = np.mean(np.array([r["ms"] for r in sub]).reshape(2, -1), axis=0)
        metrics[k] = {
            "median_ms": float(np.median(time_per_start)),
            "mean_ms": float(time_per_start.mean()),
            "mean_expansions": float(np.mean([r["expanded"] for r in sub])),
        }
    report = {
        "starts": len(starts),
        "repetitions": 2,
        "cpu_threads": 1,
        "machine": platform.machine(),
        "system": platform.system(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "metrics": metrics,
        "rows": records,
    }
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=HERE / "cache/graph.npz")
    parser.add_argument("--output", type=Path, default=HERE / "results/runtime.json")
    args = parser.parse_args()
    benchmark(args.graph, args.output)
