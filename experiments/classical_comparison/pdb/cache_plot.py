"""Compare complete solves and measured one-core search cost on the fresh 4D cohort."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    folder = HERE / "results"
    meta = json.loads((folder / "cache_confirmation_selection.json").read_text())
    suite = json.loads((folder / "summary.json").read_text())[
        "cache_confirmation_test"
    ]["methods"]
    models = [
        (meta["best"] + "_w32", "Tuned classical PDB", "#676f7f"),
        ("pair_t1", "Pair PDB", "#99712e"),
        ("source_graph_w32", "3D graph model", "#0a735e"),
        ("hand_t2", "Classical frames", "#8961aa"),
    ]
    fig, (ax, side) = plt.subplots(
        1, 2, figsize=(9.4, 3.4), gridspec_kw={"width_ratios": [1.6, 1]}
    )
    fig.subplots_adjust(left=0.075, right=0.97, bottom=0.19, top=0.80, wspace=0.39)
    for i, (key, name, col) in enumerate(models):
        x = np.arange(3) + (i - 1.5) * 0.19
        v = np.array(suite[key]["per_walk"])
        ax.bar(x, v / 128 * 100, width=0.177, color=col, label=name)
        for at, c in zip(x, v):
            ax.text(at, c / 128 * 100 + 1.4, str(c), ha="center", fontsize=7, color=col)
        side.barh(3 - i, suite[key]["cpu_seconds"], color=col, height=0.6)
        side.text(
            suite[key]["cpu_seconds"] + 0.04,
            3 - i,
            f"{suite[key]['cpu_seconds']:.2f}",
            va="center",
            fontsize=8,
        )
    ax.set(
        xticks=range(3),
        xticklabels=["6 turns", "8 turns", "10 turns"],
        ylim=(0, 110),
        ylabel="Whole puzzles solved (%)",
    )
    ax.set_title(
        "Full solves out of 128 at each length", loc="left", fontsize=11, weight="bold"
    )
    side.set(
        yticks=range(4),
        yticklabels=[x[1] for x in models[::-1]],
        xlabel="Total process CPU time (s)",
        xlim=(0, max(suite[key]["cpu_seconds"] for key, _, _ in models) * 1.18),
    )
    side.tick_params(axis="y", labelsize=8)
    side.set_title(
        "384 puzzles on one CPU thread", loc="left", fontsize=11, weight="bold"
    )
    for a in (ax, side):
        a.spines[["top", "right"]].set_visible(False)
        a.tick_params(length=0)
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="upper center",
        ncol=4,
        frameon=False,
        fontsize=8,
    )
    fig.savefig(folder / "cached_pdb_transfer.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    main()
