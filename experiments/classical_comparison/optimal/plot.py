"""Show mean savings against validation-selected and strongest test-set hand orderings."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent


def main():
    locked = json.loads((HERE / "results/compact_summary.json").read_text())[
        "compared_to_hand"
    ]
    audit = json.loads((HERE / "results/hand_audit_summary.json").read_text())[
        "oracle_contrast"
    ]
    figure, axs = plt.subplots(
        1, 2, figsize=(9.5, 2.6), layout="constrained", sharey=True
    )
    for ax, metric, title in zip(
        axs,
        ("expanded", "seconds"),
        ("Change in search expansions", "Change in CPU elapsed time"),
    ):
        for y, name in enumerate(("3d_compact1", "4d_compact1")):
            for offset, record, colour, label in [
                (
                    -0.12,
                    locked[name][metric],
                    "#116a54",
                    "Validation-selected hand rule",
                ),
                (0.12, audit[name][metric], "#b05735", "Best hand rule in hindsight"),
            ]:
                mid = record["reduction_percent"]
                low, high = record["ci97_5"]
                ax.plot([low, high], [y + offset, y + offset], color=colour, lw=2.4)
                ax.scatter(
                    [mid],
                    [y + offset],
                    color=colour,
                    s=43,
                    edgecolor="white",
                    lw=0.7,
                    zorder=3,
                    label=label if y == 0 else None,
                )
        ax.axvline(0, color="#727c79", lw=1.1)
        ax.set(
            xlim=(-60, 75),
            xticks=[-50, -25, 0, 25, 50, 75],
            yticks=[0, 1],
            yticklabels=["3D-trained compact GNN", "4D-trained compact GNN"],
            ylim=(-0.45, 1.45),
            title=title,
            xlabel="Mean cost reduction",
        )
        ax.xaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.grid(axis="x", alpha=0.18)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines[["right", "top", "left"]].set_visible(False)
    axs[0].invert_yaxis()
    axs[1].legend(
        ncol=1, loc="upper left", bbox_to_anchor=(0.0, -0.4), frameon=False, fontsize=9
    )
    for ax in axs:
        ax.title.set_fontsize(13)
        ax.title.set_fontweight("semibold")
    figure.savefig(
        HERE / "results/optimal_comparison.png", dpi=220, bbox_inches="tight"
    )
    plt.close(figure)


if __name__ == "__main__":
    main()
