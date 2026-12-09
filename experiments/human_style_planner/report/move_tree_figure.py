"""Draw two true sibling groups from the four-macro move tree.

A node label is the complete sequence of face rotations from the initial state.
The arrows show the direction of neural messages, from child to parent.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


def draw_node(ax, x, y, text, *, parent=False):
    width, height = (0.72, 0.39) if parent else (0.77, 0.34)
    box = FancyBboxPatch(
        (x - width / 2, y - height / 2), width, height,
        boxstyle="round,pad=0,rounding_size=.065",
        facecolor="#1C5365" if parent else "#F3F7F7",
        edgecolor="#164958" if parent else "#647E86",
        linewidth=0.9, zorder=2,
    )
    ax.add_patch(box)
    ax.text(x, y, text, ha="center", va="center", family="DejaVu Sans",
            fontsize=12.2 if parent else 11.2, weight="semibold",
            color="white" if parent else "#172F37", zorder=3)


def draw(path):
    fig, ax = plt.subplots(figsize=(7, 1.72), facecolor="white")
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 7), ylim=(0, 1.72), aspect="equal")
    ax.axis("off")
    parent_y, child_y = 1.25, 0.30
    # For each first rotation, the legal macro successors turn the opposite face.
    for cx, first, opposite in ((2.86, "U", "R"), (5.63, "R", "U")):
        for dx, suffix in zip((-0.91, 0, 0.91), ("", "2", "′")):
            x = cx + dx
            # Separate endpoints keep the individual incoming arrows visible.
            edge = FancyArrowPatch(
                (x, child_y + .175), (cx + .19 * dx, parent_y - .200),
                arrowstyle="-|>", mutation_scale=11,
                linewidth=1.25, color="#426C72", shrinkA=1, shrinkB=1,
                zorder=1,
            )
            ax.add_patch(edge)
            draw_node(ax, x, child_y, f"{first} {opposite}{suffix}")
        draw_node(ax, cx, parent_y, first, parent=True)

    for y, label in ((parent_y, "First rotation"), (child_y, "Two rotations")):
        ax.text(.15, y, label, ha="left", va="center",
                family="DejaVu Sans", fontsize=10.1, color="#374952")

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=320, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parent / "figures" / "move_tree.png")
    draw(parser.parse_args().out)
