"""Aggregate by training seed and compare outcomes on matched 4D endpoints."""
import csv
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"


def write(rows, name):
    with (OUT / name).open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    details = {}
    for line in (OUT / "paths_ranks.jsonl").read_text().splitlines():
        run = json.loads(line)
        above, ties = np.asarray(run["above"]), np.asarray(run["tied"])
        details[run["regime"], run["training_states"], run["seed"]] = {
            "top1": (above == 0) / ties,
            "mean_rank": above + (ties + 1)/2,
            "solve_rate": np.array([r["solution"] is not None for r in run["paths"]], float)
        }
    seeds = (41, 73, 109)
    budgets = (0, 512, 2048)
    flat = []
    for regime in sorted({k[0] for k in details}):
        for n in budgets:
            row = {"regime": regime, "target_states": n}
            for stat in ("top1", "mean_rank", "solve_rate"):
                a = np.array([details[regime, n, s][stat].mean() for s in seeds])
                row[stat] = a.mean()
                row[stat + "_min_seed"] = a.min()
                row[stat + "_max_seed"] = a.max()
            flat.append(row)
    write(flat, "summary.csv")

    contrasts = []
    rng = np.random.default_rng(38723)
    for n in budgets:
        for left, right, right_n in (
            ("finetune", "scratch", n), ("head_only", "scratch", n), ("encoder_only", "scratch", n),
            ("frozen_source", "frozen_random", n), ("finetune", "head_only", n),
            ("finetune", "encoder_only", n), ("finetune", "finetune", 0),
        ):
            for metric in ("solve_rate", "top1", "mean_rank"):
                diffs = np.stack([details[left,n,s][metric] - details[right,right_n,s][metric] for s in seeds])
                by_case = diffs.mean(0)
                if metric == "solve_rate":
                    samples = rng.choice(by_case, (10000,len(by_case)), replace=True).mean(1)
                else:
                    # Test set gives each depth equal weight. Preserve the seven depth cells.
                    samples = np.mean([rng.choice(by_case[d::7], (10000,64), replace=True).mean(1)
                                       for d in range(7)], axis=0)
                lo, hi = np.quantile(samples,[.025,.975])
                contrasts.append(dict(left=left,right=right,left_budget=n,right_budget=right_n,
                                      metric=metric,delta=by_case.mean(),lo=lo,hi=hi))
    write(contrasts, "contrasts.csv")
    # Difference in differences on the additive solve-probability scale.
    interactions = []
    for n in budgets:
        effects = np.stack([details["finetune",n,s]["solve_rate"]
                            - details["head_only",n,s]["solve_rate"]
                            - details["encoder_only",n,s]["solve_rate"]
                            + details["scratch",n,s]["solve_rate"] for s in seeds])
        per_case = effects.mean(0)
        samples = rng.choice(per_case, (10000, len(per_case)), replace=True).mean(1)
        lo, hi = np.quantile(samples, [.025,.975])
        interactions.append(dict(target_states=n,interaction=per_case.mean(),lo=lo,hi=hi))
    write(interactions, "interaction.csv")


if __name__ == "__main__":
    main()
