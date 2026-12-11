"""Figure 8 of the final report: next-action top-1 accuracy by CFOP stage.

Usage (from experiments/human_style_planner):
    python report/stage_accuracy_figure.py action_effect/results/metrics.json report/figures/stage_accuracy.png
"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

metrics_path, out = sys.argv[1], sys.argv[2]
held = json.load(open(metrics_path))["held_out"]
stages = [("cross", "Cross"), ("pairs", "F2L pairs"), ("last_layer", "Last layer")]
arms = [  # (metrics key, label, color) -- same keys as the 72.02 / 74.91 / 75.29 table rows
    ("before_tree_context", "Piece-feature boosted trees + history", "#a3acb5"),
    ("before_rewired", "Rewired pair graph + history", "#c28b6e"),
    ("before_physical", "Corner–edge pair GNN + history", "#1f6f78"),
]
vals = np.array([[100 * held[s]["metrics"][k]["top1"] for s, _ in stages] for k, _, _ in arms])

fig, ax = plt.subplots(figsize=(9, 5.014), dpi=220)
x = np.arange(len(stages))
w = 0.26
for i, (_, label, color) in enumerate(arms):
    bars = ax.bar(x + (i - 1) * w, vals[i], w, color=color, label=label)
    for b, v in zip(bars, vals[i]):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.8, f"{v:.2f}", ha="center", va="bottom", fontsize=9)
ax.set_xticks(x, [name for _, name in stages], fontsize=11)
ax.set_ylabel("Top-1 next-action accuracy (%)", fontsize=11)
ax.set_ylim(0, 100)
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="upper left", fontsize=10)
fig.tight_layout()
fig.savefig(out)
print(vals.round(2))
