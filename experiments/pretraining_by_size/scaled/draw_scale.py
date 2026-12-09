"""Plot the paired transfer effect on full solutions at the larger training scale."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent

def draw():
    results = json.loads((HERE / "eval_results/summary.json").read_text())
    sizes = (2, 3, 4, 5)
    groups = [(32768, 1, "#25756C", "o", "32,768 puzzles · 1 pass"),
              (32768, 4, "#485C9A", "s", "32,768 puzzles · 4 passes"),
              (131072, 1, "#AD5629", "^", "131,072 puzzles · 1 pass")]
    fig, ax = plt.subplots(figsize=(9, 2.55))
    rows = results["by_size_epoch"]
    offsets = [-.20, 0, .20]
    for off, (examples, epochs, color, marker, legend) in zip(offsets, groups):
        data = sorted((r for r in rows if r["examples"] == examples and r["epoch"] == epochs),
                      key=lambda r: r["size"])
        assert [r["size"] for r in data] == list(sizes)
        gaps = [100*r["gain"] for r in data]
        lo = [val - 100*r["paired_ci95"][0] for val, r in zip(gaps, data)]
        hi = [100*r["paired_ci95"][1] - val for val, r in zip(gaps, data)]
        ax.errorbar([k+off for k in sizes], gaps, yerr=[lo, hi], color=color, fmt=marker,
                    capsize=3, elinewidth=1.5, ms=6, label=legend)
    ax.axhline(0,color="#5C696D",lw=1,zorder=0)
    ax.set_xticks(sizes,[f"Side {s}" for s in sizes])
    ax.set_xlim(1.55,5.45)
    ax.set_ylabel("Pretraining gain\n(percentage points)")
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",lw=.6,alpha=.2)
    ax.legend(loc="lower center",bbox_to_anchor=(.5,1.01),frameon=False,ncol=3,fontsize=9.5)
    fig.tight_layout(pad=.45)
    for ext in ("pdf", "png"):
        fig.savefig(HERE.parent / "figures" / f"scale-transfer.{ext}", dpi=200,
                    bbox_inches="tight", pad_inches=.05)
    plt.close(fig)

if __name__ == "__main__":
    draw()
