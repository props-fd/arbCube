"""Audit frozen cube policies on source-reported turns and rotation-novel states."""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import torch


ARMS = ("physical", "original", "rewired", "tree", "tree_counts", "tree_context", "ngram")


def trajectory_checks(root, solve, moves, origin):
    starts = np.flatnonzero(np.r_[True, solve[1:] != solve[:-1]])
    ends = np.r_[starts[1:], len(solve)]
    bounds = {int(solve[start]): (start, end) for start, end in zip(starts, ends)}
    people = {}
    with gzip.open(root / "data/human_trajectories.jsonl.gz", "rt") as source:
        for row in map(json.loads, source):
            key = row["row_id"]
            lo, hi = bounds[key]
            if not (np.array_equal(row["actions"], moves[lo:hi])
                    and np.array_equal(row["action_origin"], origin[lo:hi])):
                raise ValueError(f"Source turn alignment failed on trajectory {key}.")
            people[key] = row["athlete"]
    if len(bounds) != len(people) or np.any(moves[origin == 0] >= 18):
        raise ValueError("Unexpected turn encoding or trajectory coverage.")
    return people


def prepare_data(root):
    from cubie_audit import rotation_keys
    from run import histories
    with np.load(root / "data/human_states.npz") as raw:
        s, moves, sid, split, origin = (raw[k] for k in ("state", "move", "solve_id", "split", "action_origin"))
    train, test = (np.flatnonzero(split == i) for i in (0, 2))
    h, pos = histories(moves, sid)
    history_width = h.shape[1]
    for shift in range(1, history_width + 1):
        has_prev = pos >= shift
        prev = np.flatnonzero(has_prev) - shift
        if not (np.array_equal(h[has_prev, -shift], moves[prev]) and np.all(h[~has_prev, -shift] == 27)):
            raise ValueError("History order or padding check failed.")
    clean = pos >= history_width
    for shift in range(1, history_width + 1):
        clean[shift:] &= origin[:-shift] <= 1
    keys = rotation_keys(s[np.r_[train, test]])
    seen = set(keys[:len(train)])
    novel = np.fromiter((k not in seen for k in keys[len(train):]), bool, len(test))
    people = trajectory_checks(root, sid, moves, origin)
    if set(people[k] for k in np.unique(sid[train])) & set(people[k] for k in np.unique(sid[test])):
        raise ValueError("Athlete overlap between training and test sets.")
    names, ids = np.unique([people[k] for k in sid[test]], return_inverse=True)
    direct = origin[test] == 0
    masks = {
        "all": np.ones(len(test), dtype=bool),
        "direct_face_turn": direct,
        "original_cube_rotation": origin[test] == 1,
        "wide_slice_expansion_face": origin[test] == 2,
        "wide_slice_expansion_rotation": origin[test] == 3,
        "rotation_novel": novel,
        "rotation_novel_direct_face_turn": novel & direct,
        "ten_unexpanded_prior_actions_novel_direct_face_turn": novel & direct & clean[test],
        "at_least_ten_previous_moves_on_novel_boards": novel & (pos[test] >= 10),
    }
    return s[test], moves[test], sid[test], h[test], masks, ids, len(names)


def main(args):
    sys.path.insert(0, str(args.policy_dir.resolve()))
    sys.path.insert(0, str(args.root.resolve() / "model"))
    from context_policy import ContextPolicy
    torch.set_num_threads(1)
    s, y, sid, h, masks, actors, n_athletes = prepare_data(args.root)
    rng = np.random.default_rng(288)
    weights = rng.multinomial(n_athletes, np.full(n_athletes, 1 / n_athletes), size=8000)
    stats = {}
    for name, mask in masks.items():
        n = np.bincount(actors[mask], minlength=n_athletes)
        stats[name] = {"n_actions": int(n.sum()), "n_solves": int(len(np.unique(sid[mask]))),
                       "n_athletes": int(np.sum(n > 0)), "metrics": {}, "physical_minus_arm_top1": {}}
    print("Matched cases", {name: rec["n_actions"] for name, rec in stats.items()}, flush=True)
    for arm in ARMS:
        policy = ContextPolicy(args.root, args.weights_dir, arm)
        try:
            logp = policy.predict(s, h)
        finally:
            policy.close()
        if logp.shape != (len(y), 27) or not np.isfinite(logp).all() or not np.allclose(np.exp(logp).sum(1), 1, atol=1e-5):
            raise ValueError(f"Malformed log probabilities in {arm}.")
        correct = logp.argmax(1) == y
        nll = -logp[np.arange(len(y)), y]
        if arm == "physical":
            target = correct
        for name, mask in masks.items():
            rec = stats[name]
            actor = actors[mask]
            counts = np.bincount(actor, minlength=n_athletes)
            present = counts > 0
            successes = np.bincount(actor, correct[mask], minlength=n_athletes)
            rec["metrics"][arm] = {"top1": float(correct[mask].mean()), "mean_nll": float(nll[mask].mean(dtype=np.float64)),
                                   "equal_athlete_weight_top1": float((successes[present]/counts[present]).mean())}
            if arm != "physical":
                diff = target[mask].astype(float) - correct[mask]
                totals = np.bincount(actor, weights=diff, minlength=n_athletes)
                denom = weights @ counts
                ok = denom > 0
                boot = (weights[ok] @ totals) / denom[ok]
                lo, hi = np.quantile(boot, [.025, .975])
                rec["physical_minus_arm_top1"][arm] = {"delta": float(diff.mean()), "ci95": [float(lo), float(hi)]}
        print(arm, stats["rotation_novel_direct_face_turn"]["metrics"][arm], flush=True)
    result = {
        "scope": "Frozen predictors on identical historical actions; history includes only the last ten actions before each decision.",
        "novelty": "Center-relative board absent from human training states under all 24 proper cube rotations, ignoring history.",
        "direct": "action_origin == 0 in the human trajectory, covering literal source face turns.",
        "clean_history": "At least ten previous actions, all ten labeled direct face turns or source rotations (action_origin <= 1).",
        "uncertainty": "Percentile 95% paired athlete-cluster bootstrap of the action-weighted top-one difference, 8,000 draws, seed 288.",
        "by_slice": stats,
    }
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--policy-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--weights-dir", required=True, type=Path)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args())
