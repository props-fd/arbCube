"""Aggregate paired full-puzzle solve outcomes and plot cross-dimensional transfer."""

import collections
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def read(name):
    return [json.loads(l) for l in (HERE / name).read_text().splitlines()]


def paired(a, b):
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    boot = np.random.default_rng(552810).choice(diff, size=(12000, len(diff)), replace=True).mean(1)
    result = {
        "n": len(diff),
        "mean_difference": diff.mean(),
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
    }
    if set(np.unique(diff)) <= {-1, 0, 1}:
        result.update(a_only=int((diff == 1).sum()), b_only=int((diff == -1).sum()))
    return result


def main():
    rows = {r["start"]: r for r in read("solutions/results/paths.jsonl")}
    for source in ("patch_paths", "control_paths"):
        for r in read(f"patches/results/{source}.jsonl"):
            rows[r["start"]]["methods"].update(r["methods"])
    cells = collections.defaultdict(list)
    for r in rows.values():
        if r["walk_length"] < 20:
            cells[r["dimension"], r["walk_length"]].append(r["methods"])
    out = {}
    for (d, k), cell in cells.items():
        solved = {m: np.array([r[m]["solution"] is not None for r in cell]) for m in cell[0]}
        assert len(cell) == 48
        active = np.stack([solved[f"axes_{s}"] for s in range(3)]).mean(0)
        whole = np.stack([solved[f"all_{s}"] for s in range(3)]).mean(0)
        out[f"{d}D/{k}"] = {
            "n": len(cell),
            "counts": {m: int(v.sum()) for m, v in solved.items()},
            "mean_active_vs_all": paired(active, whole),
        }
    # Restrict fresh confirmation to distinct endpoints absent from discovery.
    confirm = [r for r in read("patches/results/confirmation_paths.jsonl") if r["walk_length"] == 6]
    assert len({r["start"] for r in confirm}) == len(confirm) == 96
    assert not any(r["start"] in rows for r in confirm)
    flags = {
        m: [r["methods"][m]["solution"] is not None for r in confirm] for m in confirm[0]["methods"]
    }
    out["fresh_5D_6"] = {
        "n": len(confirm),
        "counts": {m: sum(v) for m, v in flags.items()},
        "axes_vs_all": paired(flags["axes_0"], flags["all_0"]),
        "axes_vs_linear": paired(flags["axes_0"], flags["linear"]),
    }
    dest = HERE / "results"
    dest.mkdir(exist_ok=True)
    (dest / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 3.9), sharey=True)
    for ax, d in zip(axes, (3, 4, 5)):
        for name, label, style, color in [
            ("gnn", "Archived whole-cube GNN", "o-", "#483e87"),
            ("axes", "Patch GNN, active axes", "o-", "#007b75"),
            ("all", "Same patch GNN, all axes", "s--", "#ba4d26"),
            ("linear", "Linear, active axes", "^:", "#405660"),
        ]:
            values = np.array(
                [
                    [out[f"{d}D/{k}"]["counts"][m] / 48 for k in (4, 6, 8)]
                    for m in (
                        [f"{name}_{s}" for s in range(3)] if name in ("axes", "all") else [name]
                    )
                ]
            )
            ax.plot([4, 6, 8], values.mean(0), style, label=label, color=color, ms=5)
            if len(values) > 1:
                ax.fill_between([4, 6, 8], values.min(0), values.max(0), color=color, alpha=0.11)
        ax.set(
            title=f"{d} dimensions",
            xlabel="Generating quarter turns",
            xticks=[4, 6, 8],
            ylim=(-0.04, 1.04),
        )
        ax.grid(axis="y", alpha=0.23)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Fraction completely solved")
    fig.legend(
        *axes[0].get_legend_handles_labels(), ncol=2, loc="lower center", frameon=False, fontsize=9
    )
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.savefig(dest / "transfer.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    main()
