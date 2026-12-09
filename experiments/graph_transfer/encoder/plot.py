"""Plot complete solve rates and paired graph-by-pretraining interactions."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
TEAL = "#08695B"
RUST = "#AF5B34"
DARK = "#163238"
GREY = "#53696A"
PALE = "#D5E1DD"


def main():
    data = json.loads((HERE / "results/summary.json").read_text())
    fresh = json.loads((HERE / "results/replication_summary.json").read_text())
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "text.color": DARK,
            "axes.labelcolor": DARK,
            "xtick.color": GREY,
            "ytick.color": GREY,
            "axes.edgecolor": PALE,
            "savefig.facecolor": "white",
        }
    )
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10.2, 3.55), gridspec_kw={"width_ratios": [1.5, 1]}
    )
    fig.subplots_adjust(left=0.065, bottom=0.24, top=0.77, right=0.981, wspace=0.27)
    for ax in (left, right):
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
    group = np.array([0, 1, 2.5, 3.5])
    width = 0.34
    dims = ["4", "4", "5", "5"]
    for i, (name, label, colour) in enumerate(
        [("source", "3D-trained encoder", TEAL), ("random", "Random encoder", RUST)]
    ):
        values = np.array(
            [
                np.mean(data[d]["counts"][name + suffix]) / 128 * 100
                for d, suffix in zip(dims, ["", "_rewired", "", "_rewired"])
            ]
        )
        xpos = group + (i - 0.5) * width
        left.bar(xpos, values, width=width * 0.9, color=colour, label=label, zorder=3)
        for x, y in zip(xpos, values):
            left.text(
                x,
                y + 1.7,
                f"{y:.0f}",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=colour,
                fontweight="bold",
            )
    left.set_ylim(0, 67)
    left.set_yticks([0, 20, 40, 60])
    left.set_yticklabels(["0%", "20%", "40%", "60%"])
    left.yaxis.grid(color=PALE, linewidth=0.65)
    left.set_xticks(group, ["Correct", "Rewired", "Correct", "Rewired"])
    for x, d in [(0.5, "4D"), (3, "5D")]:
        left.text(
            x,
            -0.21,
            d,
            transform=left.get_xaxis_transform(),
            ha="center",
            fontweight="bold",
        )
    left.set_title(
        "Full puzzles solved", loc="left", fontsize=13, pad=13, fontweight="bold"
    )
    left.legend(
        loc="lower left",
        bbox_to_anchor=(-0.02, 1.22),
        ncol=2,
        frameon=False,
        fontsize=9,
        columnspacing=1.5,
        handlelength=1.3,
        handletextpad=0.45,
    )
    right.spines["bottom"].set_color(PALE)
    right.axvline(0, color=GREY, lw=0.9, ls="--", zorder=1)
    right.set_yticks([2, 1, 0], ["4D", "5D", "5D repeat"], fontweight="bold")
    right.set_ylim(-0.44, 2.65)
    right.set_xlim(-2.5, 21)
    right.set_xticks([0, 5, 10, 15, 20])
    right.set_xlabel("Percentage points", labelpad=8)
    right.set_title(
        "Extra gain from correct edges\nafter 3D pretraining",
        loc="left",
        fontsize=12,
        pad=7,
        fontweight="bold",
    )
    replicate = fresh["paired"]["topology_interaction"]
    for y, d in [(2, "4"), (1, "5"), (0, "fresh")]:
        if d == "fresh":
            pts = np.array([replicate["estimate"], *replicate["ci95"]]) * 100
        else:
            effect = data[d]["paired"]["pretraining_by_graph_interaction"]
            pts = [effect[k] * 100 for k in ("estimate", "low", "high")]
        mid, lo, hi = pts
        right.errorbar(
            mid,
            y,
            xerr=[[mid - lo], [hi - mid]],
            fmt="o",
            markersize=6,
            capsize=4,
            elinewidth=2,
            capthick=1.5,
            color=TEAL,
            zorder=3,
        )
        right.text(
            mid,
            y + 0.21,
            f"+{mid:.1f}  [{lo:.1f}, {hi:.1f}]",
            ha="center",
            fontsize=9,
            color=TEAL,
        )
    fig.savefig(HERE / "results/encoder_transfer.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    main()
