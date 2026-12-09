"""Select the largest mean held-out-judge log likelihood on development scrambles only."""

import argparse, collections, json
from pathlib import Path
import sys, torch, numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "assessment"))
from human_judge import load, score

p = argparse.ArgumentParser()
p.add_argument("plans")
p.add_argument("judge")
p.add_argument("output")
args = p.parse_args()
torch.set_num_threads(1)
judge = load(args.judge)
gp = collections.defaultdict(list)
for ln in Path(args.plans).read_text().splitlines():
    r = json.loads(ln)
    gp[r["method"]].append(
        [score(judge, r["scramble_moves"], r["moves"]), r["htm"], r["timing_s"]]
    )
scores = {
    k: dict(
        n=len(v),
        mean_human_logp=float(np.mean(v, 0)[0]),
        mean_htm=float(np.mean(v, 0)[1]),
        median_seconds=float(np.median(v, 0)[2]),
    )
    for k, v in gp.items()
}
winner = max(scores, key=lambda k: scores[k]["mean_human_logp"])
print(scores, winner)
Path(args.output).write_text(json.dumps({"winner": winner, "scores": scores}, indent=2))
