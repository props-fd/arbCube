"""Plot the full-solution data efficiency and the paired solve-rate contrasts."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter

HERE = Path(__file__).resolve().parent
TEAL, BROWN, INK = "#006D64", "#9B4A22", "#253746"

def draw():
    data = json.loads((HERE / "solve/results/summary.json").read_text())
    rows = data["by_size_budget"]
    plt.rcParams.update({"font.size": 10.5, "axes.edgecolor": "#A8B8BA", "text.color": INK,
                         "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 4, figsize=(9.4, 3.35), sharey=True)
    for ax, size in zip(axes, (2, 3, 4, 5)):
        sub = sorted((r for r in rows if r["size"] == size), key=lambda r:r["budget"])
        assert [r["budget"] for r in sub] == [32,256,1024]
        for name, color, mk, ls in (("transfer",TEAL,"o","-"),("scratch",BROWN,"s","--")):
            ax.plot([r["budget"] for r in sub],[r[name+"_rate"] for r in sub],
                    marker=mk, ls=ls, color=color, lw=2, ms=5)
        ax.set_xscale("log",base=2)
        ax.set_xticks([32,256,1024],["32","256","1,024"])
        ax.set(xlim=(21,1574), ylim=(0,1.02), title=f"Side {size}")
        ax.grid(axis="y",lw=.6,alpha=.35)
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
        ax.set_yticks([0,.25,.5,.75,1])
        ax.spines["left"].set_visible(ax is axes[0])
        if ax is not axes[0]:
            ax.tick_params(axis="y",length=0)
    axes[0].set_ylabel("Full four-dimensional solves")
    fig.legend([Line2D([0],[0],color=TEAL,marker="o"),Line2D([0],[0],color=BROWN,marker="s",ls="--")],
               ["Pretrained, then fine-tuned","Trained from scratch"],loc="upper center",ncol=2,
               bbox_to_anchor=(.52,1.005),frameon=False)
    fig.supxlabel("Number of labeled four-dimensional training puzzles", fontsize=11, y=.018)
    fig.subplots_adjust(left=.090,right=.99,bottom=.21,top=.77,wspace=.17)
    for fmt in ("pdf","png"):
        fig.savefig(HERE / "figures" / f"solve-rates.{fmt}",dpi=210,bbox_inches="tight",pad_inches=.06)
    plt.close(fig)

def draw_updates():
    with (HERE / "solve/results/exposure_summary.json").open() as handle:
        comparison = json.load(handle)
    rows = [("All sides", comparison["pooled"])]
    rows += [(f"Side {r['size']}", r) for r in comparison["by_size"]]
    fig, ax = plt.subplots(figsize=(8.2, 2.55))
    for i, (label, row) in enumerate(rows):
        y = len(rows)-1-i
        for key, color, marker, shift in [("steps20", TEAL, "o", .13), ("steps320", BROWN, "s", -.13)]:
            v = row[key]
            lo, hi = [100*x for x in v["ci95"]]
            mid = 100*v["estimate"]
            ax.errorbar(mid, y+shift, xerr=[[mid-lo],[hi-mid]], fmt=marker, ms=5.5,
                        color=color, elinewidth=1.4, capsize=2.6)
    ax.set_yticks(range(len(rows)), [k for k, _ in reversed(rows)])
    ax.get_yticklabels()[-1].set_fontweight("bold")
    ax.set_xticks([-10,0,10,20,30])
    ax.set_xlim(-13,30)
    ax.axvline(0,color="#657A7D",lw=1)
    ax.axhline(3.5,color="#DFE6E7",lw=.85)
    ax.grid(axis="x",alpha=.25)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y",length=0)
    ax.set_xlabel("Pretrained minus scratch full-solve rate (percentage points)")
    ax.legend([Line2D([0],[0],color=TEAL,marker="o"),Line2D([0],[0],color=BROWN,marker="s")],
              ["20 updates","320 updates"],ncol=2,frameon=False,loc="lower right")
    ax.set_ylim(-.52,4.58)
    fig.subplots_adjust(left=.12,right=.97,top=.98,bottom=.25)
    for fmt in ("pdf","png"):
        fig.savefig(HERE / "figures" / f"training-steps.{fmt}",dpi=210,bbox_inches="tight",pad_inches=.06)
    plt.close(fig)


if __name__ == "__main__":
    draw()
    draw_updates()
