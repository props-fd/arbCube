"""Check projector-level split overlap, classical ceiling, and all archived full paths."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent


def encode(s):
    return np.sum(s.astype(np.int64) * 24 ** np.arange(6), axis=-1)


def main(a):
    sys.path.insert(0, str(a.solver))
    from cube import GOAL, apply, parse

    data = {
        k: np.load(a.goals / f"{k}.npz")
        for k in ["train", "validation", "large", "official"]
    }
    enc = np.unique(
        np.concatenate(
            [
                encode(np.load(a.five / f"{k}-labels.npz")["s"])
                for k in ["train", "additional", "validation"]
            ]
        )
    )
    cal = np.unique(
        np.concatenate(
            [encode(data[k]["states"]).ravel() for k in ["train", "validation"]]
        )
    )
    result = {}
    for k in ["large", "official"]:
        states = encode(data[k]["states"])
        p = np.load(a.out / f"{k}_choices.npz")
        d = p["d"]
        shared_enc = np.isin(states, enc)
        shared_cal = np.isin(states, cal)
        clean = ~(shared_enc | shared_cal).any(1)
        x = np.load(a.features / f"{k}-features.npz")["classical"]
        raw = (
            (np.maximum(1 + x[:, 0], 2 + x[:, 1]) + 0.02 * (x[:, 2] + x[:, 3]))
            .reshape(d.shape)
            .argmin(1)
        )
        hit = lambda pr: d[np.arange(len(d)), pr] == d.min(1)
        result[k] = dict(
            encoder_overlap_boards=int(shared_enc.any(1).sum()),
            calibrator_overlap_boards=int(shared_cal.any(1).sum()),
            clean_boards=int(clean.sum()),
            graph_correct_clean=int(hit(p["graph"])[clean].sum()),
            classical_correct_clean=int(hit(p["classical"])[clean].sum()),
            raw_tuned_free_correct=int(hit(raw).sum()),
            raw_tuned_free_total=len(raw),
        )
    n_paths, n_applied = 0, 0
    archive = np.load(a.out / "official_choices.npz")
    for i, line in enumerate((a.out / "full_plans.jsonl").read_text().splitlines()):
        row = json.loads(line)
        assert row["id"] == archive["ids"][i]
        for key, path in row["plans"].items():
            assert len(parse(path["prefix"])) == archive["d"][i, int(key)]
            assert np.array_equal(
                apply(GOAL, parse(row["scramble"]) + parse(path["solution"])), GOAL
            )
            n_paths += 1
        for k, slot in row["choices"].items():
            assert slot == archive[k][i] and str(slot) in row["plans"]
            n_applied += 1
    assert i + 1 == 240
    result["replay"] = dict(
        verified_scramble_goal_pairs=n_paths, method_board_pairs=n_applied
    )
    (a.out / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--goals", type=Path, required=True)
    p.add_argument("--five", type=Path, required=True)
    p.add_argument("--features", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--solver", type=Path, default=HERE.parent / "solver")
    main(p.parse_args())
