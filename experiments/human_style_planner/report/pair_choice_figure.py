"""Draw measured human pair-choice accuracy before and after observing two face turns."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    report = json.loads((HERE.parent / "pair_intent/results/metrics.json").read_text())
    models = [
        ("distance", "Shortest pair distance"),
        ("flat", "Flat perceptron"),
        ("boosted", "Boosted trees"),
        ("shared", "Candidate-shared perceptron"),
        ("graph", "Physical graph"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.35, 2.65), sharey=True)
    y = np.arange(len(models))[::-1]
    for ax, observed, title in zip(
        axes, ("0", "2"), ("Before the first turn", "After two observed turns")
    ):
        values = np.asarray([report[observed]["accuracy"][k] for k, _ in models]) * 100
        for i, (avg, left, right) in enumerate(values):
            color = "#006b68" if models[i][0] == "graph" else "#405771"
            ax.errorbar(
                avg,
                y[i],
                xerr=[[avg - left], [right - avg]],
                fmt="o",
                color=color,
                capsize=2,
                ms=5,
            )
            ax.annotate(
                f"{avg:.1f}", (right + 0.9, y[i]), fontsize=8, va="center", color=color
            )
        ax.set_title(title, fontsize=11, loc="left", weight="bold")
        ax.set_xlim(34, 102)
        ax.set_xticks([40, 60, 80, 100])
        ax.set_xlabel("Correct pair choice (%)", fontsize=9)
        ax.grid(axis="x", color="#dbe3e7", linewidth=0.65)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=8, pad=4)
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.spines["bottom"].set_color("#ccd5d8")
    axes[0].set_yticks(y, [n for _, n in models])
    axes[0].set_ylim(-0.58, 4.55)
    fig.subplots_adjust(left=0.245, bottom=0.22, right=0.988, top=0.87, wspace=0.16)
    fig.savefig(HERE / "figures/pair_choice.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
