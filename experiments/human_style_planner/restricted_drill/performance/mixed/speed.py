"""Interleaved timing of two- and three-ply scoring on identical CPU batches."""

from pathlib import Path
import sys, time, json
import numpy as np
import torch
from extra_ply import Heuristic, reduce
from classical_live import init_symmetry_ceiling
from depth_live import init_policy


def main(drill, root):
    torch.set_num_threads(2)
    small = init_symmetry_ceiling(3)
    net = init_policy(root / "big_results/graph.pt", size=3)
    deep = Heuristic(drill)
    cmd = lambda k, g, a: deep.score(k, g, a, w=0.1, root_tie=0.0, child_tie=0.1)
    benchmark = {"hand_two": small, "graph_two": net, "hand_three": cmd}
    z = np.load(drill / "dataset/validation.npz")
    b = np.repeat(z["board"][:240], 4)
    g = np.tile(np.arange(4), 240)
    base = z["x"][:240].reshape(-1, 6, 7, 2)
    for fn in benchmark.values():
        fn(b[:32], g[:32], base[:32])
    records = {}
    for j in range(5):
        for nm in list(benchmark)[j % 3 :] + list(benchmark)[: j % 3]:
            t = time.perf_counter()
            fn = benchmark[nm]
            for i in range(0, len(b), 64):
                fn(b[i : i + 64], g[i : i + 64], base[i : i + 64])
            records.setdefault(nm, []).append(1000 * (time.perf_counter() - t) / len(b))
    res = {
        "cpu": "Apple M1 Pro CPU, two PyTorch threads, concurrent experiment load",
        "boards": 240,
        "decisions": 960,
        "batch": 64,
        "warm_latency_ms_per_decision_medians": {
            k: float(np.median(v)) for k, v in records.items()
        },
        "samples": records,
        "excludes": "initialization and computing shared root corner/edge observations",
    }
    print(res)
    (root / "threeply/timing.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(__file__).resolve().parent)
