"""Paired analysis of the fixed center-based rule on fresh held-out states."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "prospective"


def main():
    first_cases = HERE / "results" / "narrow" / "cases.jsonl"
    excluded = {json.loads(s)["start_sha256"] for s in first_cases.read_text().splitlines()}
    cases = [json.loads(s) for s in (OUT / "cases.jsonl").read_text().splitlines()]
    hashes = {r["start_sha256"] for r in cases}
    if len(hashes) != 320 or hashes & excluded:
        raise ValueError("Expected 320 unique endpoints disjoint from the first audit")
    cells = defaultdict(list)
    for case in cases:
        cells[(case["puzzle"], case["depth"], case["regime"])].append(case)
    if sorted(map(len, cells.values())) != [40] * 8:
        raise ValueError("Expected eight balanced cells")
    rng = np.random.default_rng(501923)
    rows, summary = [], {}
    for baseline in ("pretrained", "stickers"):
        all_diffs, all_draws = [], []
        regimes = []
        for (puzzle, depth, regime), cell in sorted(cells.items()):
            successes = np.array([[r["solutions"][m] is not None for m in ("switch", baseline)] for r in cell])
            difference = successes[:, 0].astype(int) - successes[:, 1].astype(int)
            draws = rng.choice(difference, size=(20000, len(cell)), replace=True).mean(axis=1)
            lo, hi = np.quantile(draws, [.025, .975])
            rows.append(dict(puzzle=puzzle, depth=depth, regime=regime, baseline=baseline,
                             n=len(cell), switch_success=int(successes[:, 0].sum()),
                             baseline_success=int(successes[:, 1].sum()),
                             switch_only=int((difference > 0).sum()), baseline_only=int((difference < 0).sum()),
                             difference=difference.mean(), bootstrap_lo=lo, bootstrap_hi=hi))
            all_diffs.append(difference.mean())
            all_draws.append(draws)
            regimes.append(regime)
        lo, hi = np.quantile(np.mean(all_draws, axis=0), [.025, .975])
        summary[baseline] = dict(equal_weight_difference=float(np.mean(all_diffs)),
                                 bootstrap_95=[float(lo), float(hi)])
        for regime in ("outer", "inner"):
            mask = np.array(regimes) == regime
            by_regime = np.mean(np.asarray(all_draws)[mask], axis=0)
            summary[baseline][regime] = dict(
                equal_weight_difference=float(np.mean(np.asarray(all_diffs)[mask])),
                bootstrap_95=np.quantile(by_regime, [.025, .975]).tolist(),
            )
    with (OUT / "paired.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
