"""Draw the actual one-hop inputs of one cubie slot in the archived whole-cube GNN."""

import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.patches import Circle, FancyArrowPatch

HERE = Path(__file__).resolve().parent
INK = "#172F32"
MUTED = "#50646A"
TEAL = "#126858"
BLUE = "#45718A"
DARK_BLUE = "#30596F"
AMBER = "#AA6229"


def draw(args):
    sys.path.insert(0, str(args.study / "solutions"))
    from puzzle import decode_move, load_engine, replay

    cube = load_engine(args.archive or args.study.parents[1] / "cubetransfer.zip")(
        "333"
    )
    from gnn import Graph

    graph = Graph(cube, "cpu")
    focus_coord = np.array([1, 1, 1])
    coords = cube.slots // 2
    focus = int(np.flatnonzero(np.all(coords == focus_coord, axis=1)).item())
    state = replay(cube, cube.solved, [decode_move("ABC", cube)])
    _, destinations, _ = graph.features(torch.from_numpy(state).long()[None])
    dest = destinations[0].numpy()
    next_slot = int(dest[focus])
    prev_slot = int(np.flatnonzero(dest == focus).item())
    nearby = np.flatnonzero(graph.A_static[0, focus].numpy())
    assert len(nearby) == 3 and len(set([focus, next_slot, prev_slot, *nearby])) == 6

    def coordinate(slot):
        return (
            "("
            + ", ".join({-1: "−1", 0: "0", 1: "+1"}[int(i)] for i in coords[slot])
            + ")"
        )

    fig, ax = plt.subplots(figsize=(10.5, 3.65))
    fig.subplots_adjust(0, 0, 1, 1)
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 3.65)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(
        0.20,
        3.37,
        "Messages received by one cubie slot",
        size=19,
        weight="bold",
        color=INK,
        va="center",
    )
    ax.text(
        0.20,
        3.02,
        "Actual 3D state after a quarter-turn of the positive A face. Coordinates are in axis order A, B, C.",
        size=10,
        color=MUTED,
        va="center",
    )
    ax.plot([0.2, 10.28], [2.80, 2.80], lw=0.8, color="#C0CFCC")
    ax.plot([4.66, 4.66], [0.52, 2.60], lw=0.8, color="#D7DEDB")
    ax.text(
        0.20,
        2.51,
        "Physical neighbors",
        size=13.5,
        weight="bold",
        color=INK,
        va="center",
    )
    ax.text(
        4.94,
        2.51,
        "Home and reverse-home relations",
        size=13.5,
        weight="bold",
        color=INK,
        va="center",
    )

    def node(point, color, letter=None):
        radius = 0.15 if letter else 0.09
        ax.add_patch(
            Circle(point, radius, facecolor=color, edgecolor="white", lw=1.2, zorder=4)
        )
        if letter:
            ax.text(
                *point,
                letter,
                ha="center",
                va="center",
                size=10.3,
                weight="bold",
                color="white",
                zorder=5,
            )
        return radius

    def arrow(a, b, color):
        v = np.subtract(b, a)
        length = np.linalg.norm(v)
        start = np.array(a) + 0.12 * v / length
        end = np.array(b) - 0.18 * v / length
        ax.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=13,
                linewidth=1.8,
                color=color,
                zorder=2,
            )
        )

    chosen = (2.28, 1.0)
    others = [(0.81, 1.63), (2.28, 1.91), (3.80, 1.63)]
    for pos, slot in zip(others, nearby):
        node(pos, BLUE)
        arrow(pos, chosen, BLUE)
        ax.text(
            pos[0],
            pos[1] + 0.20,
            coordinate(slot),
            ha="center",
            size=9.5,
            color=DARK_BLUE,
        )
    node(chosen, TEAL, "I")
    ax.text(
        chosen[0],
        0.61,
        "Selected slot   " + coordinate(focus),
        color=TEAL,
        ha="center",
        size=10.1,
        weight="bold",
    )

    positions = [(5.68, 1.56), (7.65, 1.56), (9.61, 1.56)]
    for pos, slot, letter, name, color in zip(
        positions,
        [prev_slot, focus, next_slot],
        ["Q", "I", "H"],
        ["Carries I’s piece", "Selected slot", "Home of I’s piece"],
        [AMBER, TEAL, DARK_BLUE],
    ):
        node(pos, color, letter)
        ax.text(pos[0], 1.18, name, ha="center", size=9.7, weight="bold", color=INK)
        ax.text(pos[0], 0.91, coordinate(slot), ha="center", size=10, color=MUTED)
    arrow(positions[0], positions[1], AMBER)
    arrow(positions[2], positions[1], DARK_BLUE)
    ax.text(6.68, 1.87, "Reverse-home", ha="center", size=9.8, color=AMBER)
    ax.text(8.64, 1.87, "Home", ha="center", size=9.8, color=DARK_BLUE)
    ax.text(
        0.20,
        0.22,
        "Arrows show messages entering I. Its piece belongs at H, and the piece at Q belongs at I. The learned layer also uses I’s own features.",
        size=9.8,
        color=INK,
    )
    fig.savefig(args.output, dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study", type=Path, default=HERE.parents[1] / "dimension_transfer"
    )
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "results/relations.png")
    draw(parser.parse_args())
