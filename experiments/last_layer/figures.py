"""Draw the last-layer figures and record a reproducible example of an ambiguous decision."""

import csv
import gzip
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
BLUE, ORANGE, GRAY = "#12678a", "#b35425", "#65757a"


def decision_figure():
    graph = np.load(HERE / "cache/graph.npz")
    scores = np.load(HERE / "cache/ranking.npz")
    order = np.random.default_rng(224).permutation(len(graph["states"]))
    d, child = graph["distance"], graph["children"]
    lower = scores["pdb1"]
    parents = order[int(0.8 * len(order)) :]
    parents = parents[parents != 0]
    opts = child[parents]
    tied = lower[opts] == lower[opts].min(1, keepdims=True)
    good = d[opts] < d[parents, None]
    eligible = (tied & good).any(1) & (tied & ~good).any(1)
    selected = np.where(tied, scores["rank_0"][opts], np.inf).argmin(1)
    success = good[np.arange(len(parents)), selected]
    pool = np.flatnonzero(eligible & success & (tied.sum(1) >= 3))
    i = pool[0]
    s = int(parents[i])
    candidates = sorted(np.flatnonzero(tied[i]), key=lambda a: scores["rank_0"][child[s, a]])
    example = dict(
        state_id=s,
        exact_distance=int(d[s]),
        all_parents=len(parents),
        ambiguous=int(eligible.sum()),
        rank_correct=int((success & eligible).sum()),
        random_success=float((np.sum(good & tied, 1) / tied.sum(1))[eligible].mean()),
        candidates=[
            dict(
                algorithm=str(graph["names"][a]),
                bound=int(lower[child[s, a]]),
                distance=int(d[child[s, a]]),
                score=float(scores["rank_0"][child[s, a]]),
            )
            for a in candidates
        ],
    )
    (OUT / "example.json").write_text(json.dumps(example, indent=2) + "\n")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(9.7, 3.7), gridspec_kw={"width_ratios": [1.1, 1.65]}
    )
    state = graph["states"][s].reshape(6, 3, 3)
    colors = ["#f4cc47", "#dc7c33", "#318f68", "#f7f5ed", "#c64749", "#3788c3"]
    # Unfold around the U face; adjacent sides meet U along their top row.
    for face, (x, y), rot in [
        (0, (3, 3), 0),
        (1, (6, 3), 3),
        (2, (3, 6), 0),
        (4, (0, 3), 1),
        (5, (3, 0), 2),
    ]:
        cells = np.rot90(state[face], k=-rot)
        for (r, c), color in np.ndenumerate(cells):
            left.add_patch(
                Rectangle((x + c, y + r), 1, 1, color=colors[int(color)], ec="white", lw=1)
            )
        left.text(
            x + 1.5, y + 1.5, "URFDLB"[face], ha="center", va="center", color="black", fontsize=9
        )
    left.set(xlim=(-0.1, 9.1), ylim=(9.1, -0.1), aspect="equal", title=f"Held-out position {s}")
    left.axis("off")
    cand = candidates[:5]
    y = np.arange(len(cand))
    right.barh(
        y,
        [scores["rank_0"][child[s, a]] for a in cand],
        color=[BLUE if d[child[s, a]] < d[s] else GRAY for a in cand],
    )
    right.set_yticks(y, [str(graph["names"][a]) for a in cand], fontsize=8)
    right.set(
        xlabel="Learned priority (lower is preferred)",
        title="Candidates tied on the symbolic bound",
    )
    right.invert_yaxis()
    right.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "decision.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


def search_figure():
    with gzip.open(OUT / "search_rows.csv.gz", "rt") as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.7))
    groups = [
        ("pdb", "Max PDB", GRAY, "--"),
        ("gnn", "Residual GNN", ORANGE, ":"),
        ("rank", "Ranking GNN", BLUE, ":"),
        ("strong_pdb", "One-step PDB", GRAY, "-"),
        ("strong_rank", "One-step PDB + ranking GNN", BLUE, "-"),
    ]
    for key, label, color, style in groups:
        names = {key} if key in {"pdb", "strong_pdb"} else {f"{key}_{seed}" for seed in range(3)}
        sub = [r for r in rows if r["model"] in names]
        e = np.array([int(r["expansions"]) for r in sub])
        d = np.array([int(r["exact_distance"]) for r in sub])
        cut = np.arange(3, 131)
        axes[0].plot(cut, [(e <= b).mean() for b in cut], style, c=color, label=label, lw=1.8)
        depths = [depth for depth in (3, 4, 5) if (d == depth).any()]
        axes[1].plot(depths, [e[d == k].mean() for k in depths], style, marker="o", c=color, lw=1.8)
    axes[0].set(xlabel="Expansion budget", ylabel="Fraction solved optimally", ylim=(0, 1.04))
    axes[1].set(xlabel="Exact macro distance", ylabel="Mean expansions", xticks=[3, 4, 5])
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.savefig(OUT / "search.png", dpi=190, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    decision_figure()
    search_figure()
