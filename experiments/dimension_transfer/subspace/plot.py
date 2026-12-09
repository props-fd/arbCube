"""Plot primary solve rates from the stored paired experiment, with pointwise Wilson intervals."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def plot(results):
    rows = json.loads((results / "summary.json").read_text())["cells"]
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.7), sharex=True, sharey=True)
    for ax, kind, title in zip(
        axes, ("embedded", "coupled"), ("Embedded XYZ turns", "Certified four-axis coupling")
    ):
        group = [r for r in rows if r["width"] == 16 and r["stratum"] == kind]
        for i, (name, label, color, marker) in enumerate(
            [
                ("gnn", "Frozen 3D GNN", "#245d91", "o"),
                ("stickers", "Sticker agreement", "#a54b22", "s"),
                ("random", "Random GNN", "#676569", "^"),
            ]
        ):
            x = np.array([r["distance"] for r in group]) + 0.10 * (i - 1)
            y = np.array([r["models"][name]["rate"] for r in group])
            bounds = np.array([r["models"][name]["wilson95"] for r in group])
            ax.errorbar(
                x,
                y,
                yerr=np.maximum(0, np.stack([y - bounds[:, 0], bounds[:, 1] - y])),
                marker=marker,
                color=color,
                linewidth=1.8,
                capsize=3,
                label=label,
            )
        ax.set(title=title, xticks=[4, 6, 8], xlabel="Exact quarter-turn distance", ylim=(-0.025, 1.04))
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Complete solves")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=3, loc="lower center", frameon=False)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(results / "solve_rates.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot(HERE / "results")
