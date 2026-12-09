"""Paired, scramble-stratified uncertainty for the full-solve experiment."""

from collections import defaultdict
from itertools import product
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = HERE / "results"
SIZES = [2, 3, 4, 5]
BUDGETS = [32, 256, 1024]
SEEDS = [11, 29, 47]
N_BOOT = 10000


def interval(values):
    return [float(q) for q in np.quantile(values, (0.025, 0.975))]


def main():
    depths = json.loads((R / "selection.json").read_text())["lengths"]
    rng = np.random.default_rng(372059)
    seed_draw = rng.integers(3, size=(N_BOOT, 3))
    boot_index = np.arange(N_BOOT)[:, None]

    def measures(data, draws):
        transfer = data[:, :, 0]
        scratch = data[:, :, 1]
        by_seed = []
        for i, seed in enumerate(SEEDS):
            by_seed.append({"seed": seed, "transfer_rate": float(transfer[:, i].mean()),
                            "scratch_rate": float(scratch[:, i].mean())})
        gap_draws = draws[:, :, 0] - draws[:, :, 1]
        return {
            "cases": len(data), "paired_runs": int(transfer.size),
            "transfer_solved": int(transfer.sum()), "scratch_solved": int(scratch.sum()),
            "transfer_rate": float(transfer.mean()), "scratch_rate": float(scratch.mean()),
            "delta": float((transfer - scratch).mean()), "ci95": interval(gap_draws.mean(axis=1)),
            "two_way_ci95": interval(gap_draws[boot_index, seed_draw].mean(axis=1)),
            "transfer_only": int(np.sum((transfer == 1) & (scratch == 0))),
            "scratch_only": int(np.sum((transfer == 0) & (scratch == 1))), "seed_rates": by_seed,
        }

    data, draws, length_counts = {}, {}, defaultdict(list)
    for size in SIZES:
        records = [json.loads(line) for line in (R / f"test_{size}.jsonl").read_text().splitlines()]
        for d in depths:
            subset = [r for r in records if r["walk"] == d]
            ids = rng.integers(len(subset), size=(N_BOOT, len(subset)))
            for budget in BUDGETS:
                group = []
                for r in subset:
                    index = {(x["seed"], x["arm"]): x for x in r["outcomes"] if x["budget"] == budget}
                    assert len(index) == 6
                    group.append([[index[seed, arm]["solution"] is not None for arm in ("transfer", "scratch")]
                                  for seed in SEEDS])
                    for item in index.values():
                        if item["solution"] is not None:
                            length_counts[(size, budget, item["arm"])].append(len(item["solution"]))
                m = np.asarray(group, dtype=np.int8)
                assert m.shape == (64, 3, 2)
                data[size, d, budget] = m
                draws[size, d, budget] = m[ids].mean(axis=1)

    def pool(keys):
        return np.concatenate([data[key] for key in keys]), np.mean([draws[key] for key in keys], axis=0)

    out = {"sizes": SIZES, "budgets": BUDGETS, "seeds": SEEDS, "lengths": depths,
           "bootstrap_draws": N_BOOT, "by_size_budget": [], "by_depth": [],
           "by_budget": [], "by_pooled_depth": [], "change_with_more_labels": [],
           "size5_minus_size2": [], "size_slope_per_unit": []}
    for size, budget in product(SIZES, BUDGETS):
        m, boot = pool([(size, d, budget) for d in depths])
        rec = dict(size=size, budget=budget, **measures(m, boot))
        for arm in ("transfer", "scratch"):
            lengths = length_counts[(size, budget, arm)]
            rec[arm + "_median_solution_length"] = float(np.median(lengths)) if lengths else None
        out["by_size_budget"].append(rec)
        for d in depths:
            key = size, d, budget
            out["by_depth"].append(dict(size=size, budget=budget, walk=d, **measures(data[key], draws[key])))
    for budget in BUDGETS:
        keys = [(size, d, budget) for size in SIZES for d in depths]
        out["by_budget"].append(dict(budget=budget, **measures(*pool(keys))))
        for d in depths:
            out["by_pooled_depth"].append(dict(budget=budget, walk=d, **measures(
                *pool([(size, d, budget) for size in SIZES]))))

    def gap_summary(prob, boot):
        return dict(contrast=float(prob.mean()), ci95=interval(boot.mean(axis=1)),
                    two_way_ci95=interval(boot[boot_index, seed_draw].mean(axis=1)))

    for size_group in [[s] for s in SIZES] + [SIZES]:
        small, small_draws = pool([(size, d, 32) for size in size_group for d in depths])
        large, large_draws = pool([(size, d, 1024) for size in size_group for d in depths])
        means = (large - small).mean(axis=0)
        paired = large_draws - small_draws
        out["change_with_more_labels"].append(dict(sizes=size_group, **gap_summary(
            means[:, 0] - means[:, 1], paired[:, :, 0] - paired[:, :, 1])))
    centered = np.asarray(SIZES) - np.mean(SIZES)
    for budget in BUDGETS:
        estimates, sampled = [], []
        for size in SIZES:
            a, b = pool([(size, d, budget) for d in depths])
            estimates.append((a[:, :, 0] - a[:, :, 1]).mean(0))
            sampled.append(b[:, :, 0] - b[:, :, 1])
        out["size5_minus_size2"].append(dict(budget=budget, **gap_summary(
            estimates[-1] - estimates[0], sampled[-1] - sampled[0])))
        coef = centered / (centered @ centered)
        out["size_slope_per_unit"].append(dict(budget=budget, **gap_summary(
            np.tensordot(coef, estimates, axes=1), np.tensordot(coef, sampled, axes=1))))
    (R / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    for k in ("by_size_budget", "by_budget", "change_with_more_labels", "size5_minus_size2"):
        for r in out[k]:
            print(k, {a: r[a] for a in ("size", "sizes", "budget", "transfer_rate", "scratch_rate",
                                         "delta", "contrast", "ci95", "two_way_ci95") if a in r})


if __name__ == "__main__":
    main()
