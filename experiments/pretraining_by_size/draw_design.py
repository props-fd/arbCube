"""Draw the paired training design used for each physical side length."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = Path(__file__).resolve().parent

def render():
    fig, ax = plt.subplots(figsize=(9, 2.60))
    fig.subplots_adjust(0.008, 0.008, .992, .99)
    ax.set(xlim=(0, 9.6), ylim=(0, 3.2))
    ax.axis("off")
    colors = ("#006B60", "#8A4A25", "#233A49")
    def box(x, y, w, h, top, bottom, color, fill):
        r = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.035,rounding_size=0.08",
                           linewidth=1.1, edgecolor=color, facecolor=fill)
        ax.add_patch(r)
        ax.text(x + w/2, y + h*.66, top, ha="center", va="center", fontsize=11.4,
                color=color, fontweight="bold")
        ax.text(x + w/2, y + h*.31, bottom, ha="center", va="center",
                fontsize=9.4, color="#243640")
    def arrow(a, b, color):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12,
                                    linewidth=1.45, color=color, shrinkA=2, shrinkB=3))
    box(.06, 1.85, 2.29, .95, "Human solving method", "3D demonstration turns", colors[0], "#EAF5F1")
    box(2.88, 1.85, 2.15, .95, "3D practice", "All layers at side n", colors[0], "#EAF5F1")
    box(2.88, .30, 2.15, .95, "Fresh weights", "Same architecture", colors[1], "#FAEFE9")
    box(5.57, 1.85, 1.73, .95, "4D fine-tuning", "All weights update", colors[0], "#EAF5F1")
    box(5.57, .30, 1.73, .95, "4D training", "All weights update", colors[1], "#FAEFE9")
    box(7.88, 1.03, 1.58, 1.10, "Full solves", "Same held-out\npuzzles", colors[2], "#EBF0F3")
    arrow((2.37,2.315),(2.86,2.315), colors[0])
    arrow((5.06,2.315),(5.54,2.315), colors[0])
    arrow((5.06,.765),(5.54,.765), colors[1])
    arrow((7.33,2.315),(7.87,1.82), colors[0])
    arrow((7.33,.765),(7.87,1.32), colors[1])
    fig.savefig(HERE / "figures" / "training-design.pdf", bbox_inches="tight", pad_inches=.025)
    fig.savefig(HERE / "figures" / "training-design.png", dpi=200, bbox_inches="tight", pad_inches=.025)
    plt.close(fig)

if __name__ == "__main__":
    render()
