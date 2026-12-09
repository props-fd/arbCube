"""Report replayed outcomes and independent-judge means per evaluated method."""

import sys, json, collections
from pathlib import Path
import torch

r = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(r / "assessment"))
from human_judge import load, score
from trajectory import ergonomics
from statistics import mean, median

judge = load(r / "assessment/results/style_judge.pt")
torch.set_num_threads(1)
by = collections.defaultdict(list)
for path in sys.argv[1:]:
    for line in open(path):
        row = json.loads(line)
        if row.get("verified"):
            by[row["method"]].append(row)
for label, rs in by.items():
    print(
        label,
        len(rs),
        "style",
        round(mean(score(judge, z["scramble_moves"], z["moves"]) for z in rs), 4),
        "htm",
        round(mean(r["htm"] for r in rs), 2),
        "latency",
        round(median(r["timing_s"] for r in rs), 3),
        "mean moves B/D",
        round(mean(ergonomics(z["moves"])["bd_best_fixed_grip"] for z in rs), 2),
        flush=True,
    )
