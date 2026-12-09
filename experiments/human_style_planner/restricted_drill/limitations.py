"""Summarize target distributions in the sealed sample and exact training-set state overlap."""

import json
from pathlib import Path
import argparse
import numpy as np
from prepare import HERE


def main(cache, out):
    z = [dict(np.load(cache / f"{s}.npz")) for s in ("train", "validation", "test")]
    test = z[2]

    # The representation consists of two independently exact relaxations for each legal
    # first move and continuation. Count observational aliases across physical board splits.
    def key(t):
        return np.ascontiguousarray(t.reshape(-1, 84)).view("V84").ravel()

    train = key(z[0]["x"])
    val = key(z[1]["x"])
    xx = key(test["x"])
    seen = np.isin(xx, np.concatenate([train, val])).reshape(-1, 4)
    res = {
        "seen_full_two_ply_observation_by_grammar": seen.sum(0).tolist(),
        "no_seen_observation_on_board": int((~seen.any(1)).sum()),
        "total_boards": len(seen),
        "restricted_solution_longer_than_open_fraction": (test["d"] > test["d"][:, 3:])
        .mean(0)
        .tolist(),
        "no_common_optimal_first_command_across_four_grammars": int(
            (~test["y"].astype(bool).all(1).any(1)).sum()
        ),
        "common_optimum_vs_open_missing_by_grammar": (
            ~(test["y"].astype(bool) & test["y"][:, 3:]).any(2)
        )
        .sum(0)
        .tolist(),
    }
    preds = np.load(out / "test_predictions.npz")
    y = test["y"]
    board = np.arange(len(y))[:, None]
    g = np.arange(4)[None]
    clean = ~seen.any(1)
    res["clean_board_metrics"] = {
        k: int(y[board, g, preds[k]][clean].sum())
        for k in ("classical", "linear", "boost", "flat", "shared", "rewired", "graph")
    }
    (out / "aliases.json").write_text(json.dumps(res, indent=2) + "\n")
    print(res)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    main(a.cache, a.out)
