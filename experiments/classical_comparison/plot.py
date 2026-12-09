"""Generate the tesseract schematic and measured classical/learned comparisons."""

import itertools
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

H = Path(__file__).resolve().parent
TEAL = "#116856"
RUST = "#a14e2b"
DARK = "#173732"
MUTED = "#566866"
plt.rcParams.update(
    {
        "font.size": 9.5,
        "font.family": "DejaVu Sans",
        "text.color": DARK,
        "axes.labelcolor": DARK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
    }
)


def setup(ax):
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(length=0)
    ax.set_axisbelow(True)


def diagram():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.4, 3), width_ratios=[1.24, 1], layout="constrained")
    points = np.array(list(itertools.product([-1, 1], repeat=4)), dtype=float)

    def project(x):
        u, v, w, layer = x
        return np.array([u + 0.40 * w, v + 0.31 * w]) * (0.71 if layer < 0 else 1.14) + [
            0.14 * layer,
            -0.03 * layer,
        ]

    for i, p in enumerate(points):
        for j, q in enumerate(points[:i]):
            if abs(p - q).sum() != 2:
                continue
            pos = np.array([project(p), project(q)])
            # On inter-layer edges the midpoint has its own W=0 position.
            mid = pos.mean(0)
            cross = p[3] != q[3]
            color = RUST if cross else (TEAL if p[3] > 0 else "#9ba9a2")
            a.plot(pos[:, 0], pos[:, 1], color=color, lw=1.1, alpha=0.89, ls="--" if cross else "-")
            a.scatter(
                *mid, color=color, marker="s", s=18, zorder=3, edgecolors="white", linewidths=0.3
            )
    for p in points:
        a.scatter(
            *project(p),
            s=31,
            c=TEAL if p[3] > 0 else "#91a49a",
            zorder=4,
            edgecolors="white",
            linewidths=0.4,
        )
    a.axis("off")
    a.set_aspect("equal")
    a.set_title("A   The physical contact graph", weight="bold", loc="left")
    b.axis("off")
    b.set_title("B   What the guide sees", weight="bold", loc="left")
    for y, color, marker, header, sub in [
        (0.82, TEAL, "o", "Corner pieces", "16 nodes with four sticker directions"),
        (0.56, TEAL, "s", "Edge midpoints", "32 nodes with three sticker directions"),
        (
            0.27,
            RUST,
            "_",
            "Across the turned layer",
            "Score moves by the contacts they repair or break",
        ),
    ]:
        b.scatter([0.035], [y], s=65, marker=marker, color=color, transform=b.transAxes)
        b.text(0.09, y, header, weight="bold", va="center", transform=b.transAxes)
        b.text(0.09, y - 0.10, sub, fontsize=8.8, transform=b.transAxes, color=MUTED)
    fig.savefig(H / "figures/contact-graph.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def results():
    d = json.loads((H / "optimal/results/compact_summary.json").read_text())["means"]
    t = json.loads((H / "bonds/results/replication_summary.json").read_text())["by_depth"]
    fig, axes = plt.subplots(1, 3, figsize=(10.3, 3.35), layout="constrained")
    colors = [RUST, "#78a79b", TEAL]
    for ax, key, title, scale in zip(
        axes[:2],
        ["expanded", "seconds"],
        ["A   Search states expanded", "B   Search time (ms)"],
        [1, 1000],
    ):
        vals = [d[k][key] * scale for k in ["rigid", "3d_compact1", "4d_compact1"]]
        ax.bar(np.arange(3), vals, color=colors, width=0.65)
        ax.set_xticks(range(3), ["Classical", "3D\ntrained", "4D\ntrained"])
        ax.set_ylim(0, max(vals) * 1.2)
        ax.grid(axis="y", alpha=0.16)
        ax.set_title(title, fontsize=10.5, weight="bold", loc="left")
        for i, x in enumerate(vals):
            ax.text(
                i,
                x + max(vals) * 0.025,
                f"{x:.2f}" if key == "seconds" else f"{x:.1f}",
                ha="center",
            )
        setup(ax)
    a = axes[-1]
    x = np.arange(3)
    for i, (tag, label, color) in enumerate(
        zip(["classic", "source3", "learned"], ["Classical", "3D trained", "4D trained"], colors)
    ):
        vals = np.array(t[tag]) / 128 * 100
        a.plot(x, vals, marker=["s", "o", "D"][i], ms=4, color=color, lw=1.7, label=label)
    a.set_xticks(x, [8, 10, 12])
    a.set_xlabel("Generating turns")
    a.set_ylim(0, 105)
    a.set_yticks([0, 25, 50, 75, 100])
    a.grid(axis="y", alpha=0.16)
    a.set_title("C   Full solves in 15 ms (%)", fontsize=10.5, weight="bold", loc="left")
    a.legend(loc="lower left", frameon=False, fontsize=8)
    setup(a)
    fig.savefig(H / "figures/outcomes.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    diagram()
    results()
