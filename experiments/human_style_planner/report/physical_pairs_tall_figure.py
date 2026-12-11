"""Figure 7 of the final report: a taller layout of physical_pairs_figure.py.

The cube and the URF corner's three pair edges sit on top; the sticker comparisons
for each edge form a table underneath. Writes figures/physical_pairs_tall.png.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
import numpy as np

from physical_pairs_figure import HERE, physical_example
from cube import FACES, TILES

ORIGIN, SCALE = np.array([2.35, 5.05]), 1.32
PALETTE = ["#fffdf2", "#d76858", "#58aa83", "#f5cf68", "#e9a263", "#6994c4"]
COLORS = ["white", "red", "green", "yellow", "orange", "blue"]
NAMES = {"U": "Top", "R": "Right", "F": "Front"}


def project(p):
    x, y, z = p
    return ORIGIN + SCALE * np.array([.49*x - .45*z, .46*y - .14*x - .16*z])


def cube(ax, board, corner):
    for i, (xyz, normal) in enumerate(TILES):
        normal = np.asarray(normal)
        if normal.sum() != 1:
            continue
        centre = np.asarray(xyz) + normal*.5
        basis = np.eye(3)[normal == 0]
        quad = lambda r: [project(centre + u*basis[0] + v*basis[1]) for u, v in [(-r, -r), (-r, r), (r, r), (r, -r)]]
        ax.add_patch(Polygon(quad(.5), facecolor=PALETTE[board[i]], edgecolor="#51636a", linewidth=.9))
        if i in corner:
            ax.add_patch(Polygon(quad(.39), fill=False, edgecolor="#173c48", linewidth=2.2))
        if i % 9 == 4:
            ax.text(*project(centre), FACES[i//9], ha="center", va="center", fontsize=14, weight="bold", color="#122d33")
    ax.text(ORIGIN[0], 3.05, "Cube after a right-face turn", ha="center", fontsize=12.5, color="#354a53")


def node(ax, xy, w, h, text, dark=False):
    ax.add_patch(FancyBboxPatch((xy[0]-w/2, xy[1]-h/2), w, h, boxstyle="round,pad=.05,rounding_size=.1",
                                facecolor="#20576a" if dark else "#f2f6f6",
                                edgecolor="#174651" if dark else "#607d86", linewidth=1.3, zorder=2))
    ax.text(*xy, text, ha="center", va="center", fontsize=14 if dark else 13.5, weight="bold",
            color="white" if dark else "#183842", zorder=3)


def draw():
    board, corner, rows = physical_example()
    fig = plt.figure(figsize=(8.8, 6.0), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 11), ylim=(0, 7.5), aspect="equal")
    ax.axis("off")

    cube(ax, board, corner)
    centre = np.array([5.75, 5.05])
    node(ax, centre, 1.75, .62, "URF corner", dark=True)
    ax.annotate("", xy=project([1.49, 1.49, 1.49]), xytext=centre - [.95, 0],
                arrowprops={"arrowstyle": "-", "linestyle": (0, (2, 2)), "color": "#526970", "lw": 1.3}, zorder=1)
    ys = {"UR": 6.55, "UF": 5.05, "FR": 3.55}
    for key, y in ys.items():
        ax.plot([centre[0] + .9, 8.35], [centre[1], y], color="#58808a", lw=2.2, zorder=1)
        node(ax, (9.1, y), 1.45, .55, key + " edge")

    ax.plot([.35, 10.65], [2.55, 2.55], color="#c9d3d6", lw=1)
    ax.text(.35, 2.15, "Sticker colors on each shared face (corner color first)", fontsize=13.5,
            weight="bold", color="#203c46", va="center")
    for r, key in enumerate(ys):
        y = 1.55 - .55*r
        ax.text(.35, y, key + " edge", fontsize=13, weight="bold", color="#183842", va="center")
        for x, (face, a, b) in zip((2.55, 6.6), rows[frozenset(key)]):
            mark = "=" if a == b else "≠"
            ax.text(x, y, f"{NAMES[face]}:  {COLORS[a]} {mark} {COLORS[b]}", fontsize=13,
                    color="#233a43" if a == b else "#9a3b2e", va="center")
    fig.savefig(HERE / "figures" / "physical_pairs_tall.png", dpi=260, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw()
