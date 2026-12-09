"""Plot first-move and full-path comparisons from the fixed fresh 4D test."""

import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def main():
    data = json.loads((HERE / "results/summary.json").read_text())
    rows = data["fewshot_ranking"]["fresh"]["192"]["depths"]
    sols = json.loads((HERE / "results/fewshot_paths.json").read_text())
    colors = {"gnn": "#0b735c", "scratch": "#47738f", "pdb": "#b86a36"}
    names = {
        "gnn": "3D pretraining + 192 4D labels",
        "scratch": "192 4D labels from scratch",
        "pdb": "Classical two-ply pattern database",
    }
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.5), gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(top=0.82, bottom=0.30, left=0.075, right=0.995, wspace=0.32)
    for name in names:
        a.plot(
            [4, 5, 6],
            [100 * rows[str(k)][name] for k in (4, 5, 6)],
            marker="o",
            color=colors[name],
            lw=2,
            label=names[name],
        )
    a.set(
        title="A   A shortest-path move ranked first",
        xlabel="Certified shortest distance",
        ylabel="Correct first move (%)",
        xticks=[4, 5, 6],
        ylim=(50, 101),
    )
    a.legend(frameon=False, loc="upper left", bbox_to_anchor=(-0.01, -0.28), ncol=2, fontsize=8)
    nums = [sols["classical"]["6"]["solves"], sols["fewshot_3d_192_6029"]["6"]["solves"]]
    b.bar([0, 1], nums, color=[colors["pdb"], colors["gnn"]], width=0.52)
    for k, n in enumerate(nums):
        b.text(k, n + 2, f"{n}/128", ha="center", weight="bold")
    b.set(
        title="B   Full solves at distance six",
        ylabel="4D puzzles solved",
        ylim=(0, 128),
        xticks=[0, 1],
        xticklabels=["Classical", "3D → 4D GNN"],
    )
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
        ax.set_axisbelow(True)
        ax.title.set_fontsize(12)
        ax.title.set_weight("bold")
    fig.savefig(HERE / "results/transfer.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
