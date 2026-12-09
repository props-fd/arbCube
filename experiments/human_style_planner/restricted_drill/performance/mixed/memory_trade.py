"""Compare compact four/five-piece pattern allocations at the graph's inference budget."""

from pathlib import Path
from itertools import combinations
import json, numpy as np
from model import Policy
from baseline import measure, hand


def load(split):
    f = np.load("data2/" + split + ".npz")
    e = np.load("data5/" + split + ".npz")
    return (
        f["x"].astype("f4"),
        e["x"].astype("f4"),
        f["base"].astype("f4"),
        f["y"].reshape(-1, 6),
    )


def bound(arrays, q):
    x = np.concatenate(arrays, axis=-1)
    return hand(x, q)


def score_h(a, ids):
    fi, ei, base, y = a
    parts = (
        [base]
        + ([fi[..., ids[0]]] if ids[0] else [])
        + ([ei[..., ids[1]]] if ids[1] else [])
    )
    return parts, y


def main():
    va = load("validation")
    summary = {}
    size = sum(p.numel() * p.element_size() for p in Policy().parameters())
    budget = 725760 + size
    for nf in (0, 1, 2, 3):
        nq = min(16, (budget - nf * 226800) // 45360)
        # Nested allocation: select one projection at a time by validation accuracy
        # with fixed weights, then retune the final small weight grid.
        chosen = [[], []]
        for kind, count in ((1, nf), (0, nq)):
            for j in range(count):
                results = []
                for idx in range(16):
                    if idx in chosen[kind]:
                        continue
                    proposed = [v.copy() for v in chosen]
                    proposed[kind].append(idx)
                    parts, y = score_h(va, proposed)
                    score = measure(bound(parts, (0.3, 1, 0.15)), y)
                    results.append((score, -idx))
                chosen[kind].append(-max(results)[1])
        parts, y = score_h(va, chosen)
        q = max(
            (
                (w, g, b)
                for w in (0, 0.1, 0.3, 0.65, 1.0)
                for g in (0.5, 1.0, 1.5)
                for b in (0, 0.15, 0.5)
            ),
            key=lambda p: measure(bound(parts, p), y),
        )
        summary[str(nf)] = {
            "ids": chosen,
            "params": q,
            "validation": measure(bound(parts, q), y),
            "distance_bytes": nq * 45360 + nf * 226800,
            "graph_comparison_budget": budget,
        }
        print("val", nf, summary[str(nf)], flush=True)
    test = load("test")
    for key, r in summary.items():
        p, y = score_h(test, r["ids"])
        z = bound(p, r["params"])
        r["test"] = measure(z, y)
        np.save("classical/memory_" + key + ".npy", z.astype("f4"))
    Path("classical/memory.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
