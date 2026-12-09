"""Show which 5D sticker sends its color to one observed receiver."""

import argparse
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import torch

from run import descriptors
from unmasked import LayerCopy, layer

HERE = Path(__file__).resolve().parent


def plot(study):
    sys.path.insert(0, str(study / "solutions"))
    from puzzle import load_engine

    torch.set_num_threads(1)
    cube = load_engine(study.parents[1] / "cubetransfer.zip")("33333")
    desc = (0, 2, 1, 2, 1)
    action = descriptors(cube).index(desc)
    ids, coords = layer(cube.pos, cube.slots[cube.slot_of], desc)
    points = cube.pos[ids]
    # Receiver on +A with zero D and E. Compare senders at the same planar position.
    receiver = np.flatnonzero((points == [3, 0, 2, 0, 0]).all(1)).item()
    sources = (points[:, :3] == [3, 2, 0]).all(1)
    places = np.where(sources)[0]
    assert len(places) == 9
    true_sender = cube.gather[action, ids[receiver]]
    assert (cube.pos[true_sender] == [3, 2, 0, 0, 0]).all()
    model = LayerCopy()
    model.load_state_dict(
        torch.load(HERE / "results/whole_layer.pt", map_location="cpu", weights_only=True)
    )
    grids = []
    with torch.no_grad():
        for disabled in (False, True):
            if disabled:
                model.spectator_weight.zero_()
            p = model(coords)[receiver].numpy()
            mat = np.zeros((3, 3))
            for s in places:
                x, y = points[s, 3:] // 2 + 1
                mat[y, x] = 100 * p[s]
            grids.append(mat)
    print([x.round(2).tolist() for x in grids])
    colors = LinearSegmentedColormap.from_list("prob", ["#eef4f0", "#72ba9e", "#086652"])
    fig, axes = plt.subplots(
        1, 3, figsize=(9.2, 2.9), gridspec_kw={"wspace": 0.46}, layout="constrained"
    )
    ax = axes[0]
    for x in (-1, 0, 1):
        ax.plot([x, x], [-1, 1], color="#ccdad5", zorder=1)
        ax.plot([-1, 1], [x, x], color="#ccdad5", zorder=1)
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            ax.scatter([x], [y], s=26, color="#617a72", zorder=2)
    ax.annotate(
        "",
        xy=(0.03, 0.98),
        xytext=(0.98, 0.04),
        arrowprops=dict(arrowstyle="-|>", color="#116e58", lw=2.4, connectionstyle="arc3,rad=.34"),
    )
    ax.scatter([1], [0], color="#bd632d", s=65, zorder=5)
    ax.scatter([0], [1], color="#116e58", s=65, zorder=5)
    ax.text(1.07, 0.06, "sender", fontsize=9, color="#884619", ha="left")
    ax.text(0.08, 1.1, "receiver", fontsize=9, color="#116e58")
    ax.set(
        xlim=(-1.4, 1.7),
        ylim=(-1.4, 1.5),
        aspect="equal",
        xlabel="B coordinate",
        ylabel="C coordinate",
        xticks=[-1, 0, 1],
        yticks=[-1, 0, 1],
    )
    ax.set_title("A   One turn in the BC plane", fontsize=11, loc="left", weight="bold")
    for ax, grid, title in zip(
        axes[1:], grids, ["B   Learned edge weight", "C   Weight set to zero"]
    ):
        ax.imshow(grid, origin="lower", vmin=0, vmax=100, cmap=colors)
        for y in range(3):
            for x in range(3):
                value = grid[y, x]
                label = f"{value:.1f}" if value >= 0.05 else "<0.1"
                ax.text(
                    x,
                    y,
                    label,
                    va="center",
                    ha="center",
                    size=10,
                    color="white" if value > 50 else "#183c30",
                    weight="bold" if x == y == 1 else "normal",
                )
        ax.set(
            xticks=[0, 1, 2],
            yticks=[0, 1, 2],
            xticklabels=["−1", "0", "+1"],
            yticklabels=["−1", "0", "+1"],
            xlabel="D coordinate",
            ylabel="E coordinate",
        )
        ax.set_title(title, fontsize=11, loc="left", weight="bold")
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(length=0, labelsize=8)
    fig.savefig(HERE / "results/senders.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=HERE.parents[1] / "dimension_transfer")
    plot(p.parse_args().study.resolve())
