"""Build tables and the transfer figure from per-start search records."""

import csv
import json
from collections import defaultdict
from math import sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BUDGETS = ("narrow", "archive_width")
MODELS = ("pretrained", "stickers", "random")


def wilson(solved, n):
    z = 1.959963984540054
    p = solved / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0., center - radius), min(1., center + radius)


def main():
    directory = HERE / "results"
    groups = defaultdict(list)
    starts = {}
    for budget in BUDGETS:
        cases = [json.loads(line) for line in (directory / budget / "cases.jsonl").read_text().splitlines()]
        identities = sorted((r["puzzle"], r["depth"], r["regime"], r["index"], r["start_sha256"])
                            for r in cases)
        if starts and starts[BUDGETS[0]] != identities:
            raise ValueError("Search budgets have different suites")
        starts[budget] = identities
        for row in cases:
            base = (budget, row["puzzle"], row["depth"], row["regime"])
            if row["regime"] == "outer" and row["misplaced_centers"]:
                raise AssertionError("Outer turns changed center colors")
            groups[(*base, "all", "")].append(row)
            groups[(*base, "inner_turns", row["inner_turns"])].append(row)
            if row["regime"] == "inner":
                groups[(*base, "displaced_centers", int(row["misplaced_centers"] > 0))].append(row)

    rate_rows, paired_rows, cells = [], [], {}
    for key, cases in groups.items():
        base = dict(zip(("budget", "puzzle", "depth", "regime", "subgroup", "value"), key))
        n = len(cases)
        for model in MODELS:
            paths = [r["solutions"][model] for r in cases if r["solutions"][model] is not None]
            lo, hi = wilson(len(paths), n)
            rate_rows.append(dict(**base, model=model, n=n, solved=len(paths), rate=len(paths)/n,
                                  wilson_lo=lo, wilson_hi=hi,
                                  mean_solution_length=sum(map(len, paths))/len(paths) if paths else ""))
            if key[-2] == "all":
                cells[(*key[:4], model)] = (len(paths)/n, lo, hi)
        for comparand in ("stickers", "random"):
            outcomes = [(r["solutions"]["pretrained"] is not None, r["solutions"][comparand] is not None)
                        for r in cases]
            wins, losses = outcomes.count((True, False)), outcomes.count((False, True))
            paired_rows.append(dict(**base, comparand=comparand, n=n, gnn_only=wins, baseline_only=losses,
                                    both=outcomes.count((True, True)), neither=outcomes.count((False, False)),
                                    difference=(wins-losses)/n))
    for name, rows in (("rates.csv", rate_rows), ("paired.csv", paired_rows)):
        with (directory / name).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

    suites = [("333", "all"), ("444", "outer"), ("444", "inner"),
              ("555", "outer"), ("555", "inner"), ("3333", "all")]
    labels = ["3³", "4³ outer", "4³ inner", "5³ outer", "5³ inner", "3⁴"]
    fig, axes = plt.subplots(2, 2, figsize=(9, 6.4), sharex=True, sharey=True)
    for row, depth in enumerate((4, 6)):
        for col, budget in enumerate(BUDGETS):
            ax = axes[row, col]
            for model, offset, color, marker, label in (
                ("pretrained", -.11, "#176491", "o", "Frozen 3³ GNN"),
                ("stickers", .11, "#AF592C", "s", "Sticker count"),
            ):
                values = [cells[budget, p, depth, r, model] for p, r in suites]
                ax.errorbar([i + offset for i in range(len(suites))], [v[0] for v in values],
                            yerr=[[max(0., v[0]-v[1]) for v in values], [max(0., v[2]-v[0]) for v in values]],
                            fmt=marker, color=color, markersize=4.5, capsize=2, lw=1.1, label=label)
            ax.set(title=f"Depth {depth}   ·   Beam {4 if budget == 'narrow' else 32}", ylim=(-.03, 1.04),
                   xticks=range(len(suites)), xticklabels=labels, yticks=[0, .25, .5, .75, 1])
            ax.grid(axis="y", color="#dddddd", lw=.6)
            ax.spines[["top", "right"]].set_visible(False)
            if col == 0:
                ax.set_ylabel("Fraction solved")
            ax.tick_params(axis="x", labelrotation=30)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=2, frameon=False)
    fig.tight_layout(rect=[0, .05, 1, 1])
    fig.savefig(directory / "transfer.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
