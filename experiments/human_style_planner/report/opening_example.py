"""Show the actual inputs behind one disagreement on a difficult competition scramble."""

import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "pattern_witness"))
from bank import features, open_bank
from cube import display, EDGES, CORNERS, GOAL, FACES


def main(cache):
    path = ROOT / "pattern_witness/full_data_classical/results/rows-extra.npz"
    panel = np.load(path)
    correct = panel["optimal_moves"]
    rows = np.arange(len(correct))
    graph_hit = correct[rows, panel["graph"]].astype(bool)
    classic_hit = correct[rows, panel["selected"]].astype(bool)
    index = np.flatnonzero((panel["depth"] >= 9) & graph_hit & ~classic_hit)[0]
    position = panel["states"][index]
    all_features = features(open_bank(cache), [position])[0].astype(int)
    pieces = [*EDGES[4:9], CORNERS[4]]
    names = ["".join(FACES[c] for c in GOAL[p]) for p in pieces]
    colormap = ListedColormap(["#00837d", "#f1eee9", "#b66c42"])
    norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], colormap.N)
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.15))
    for axis, key, name in zip(axes, ("graph", "selected"), ("Graph", "Classical")):
        first = int(panel[key][index])
        face = first // 3
        seconds = [3 * ((face + offset) % 6) + power
                   for offset in range(1, 6) for power in range(3)]
        observed = all_features[first]
        effect = observed[1:] - observed[:1]
        # Both panels sort by absolute face-move index so their rows can be read alike.
        order = np.argsort(seconds)
        axis.imshow(effect[order], cmap=colormap, norm=norm, interpolation="nearest",
                    origin="upper", aspect="auto")
        axis.set_xticks(range(6), names, fontsize=7)
        axis.set_yticks(range(15), [display([seconds[i]]) for i in order], fontsize=6)
        axis.tick_params(labelleft=True, length=0, pad=3)
        axis.set_xlabel("Piece omitted from each five-piece table", fontsize=8)
        axis.set_title(f"{name} first move: {display([first])}", fontsize=10, loc="left")
    axes[0].set_ylabel("Available second move", fontsize=8)
    legend = [Patch(facecolor=color, label=text) for color, text in
              zip(colormap.colors, ["One turn closer", "Unchanged", "One turn farther"])]
    fig.legend(handles=legend, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.subplots_adjust(left=.085, right=.98, wspace=.24, top=.89, bottom=.24)
    fig.savefig(HERE / "figures/opening_example.png", dpi=210, bbox_inches="tight")
    plt.close(fig)
    print(json.dumps(dict(id=str(panel["ids"][index]), depth=int(panel["depth"][index]),
                          competition=str(panel["groups"][index]), graph=display([int(panel["graph"][index])]),
                          classical=display([int(panel["selected"][index])]),
                          optimal=[display([i]) for i in np.flatnonzero(correct[index])])))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    main(p.parse_args().cache)
