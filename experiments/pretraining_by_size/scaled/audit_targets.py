"""Recheck all released target splits and fitted readouts using saved artifacts."""

import json
import numpy as np
import torch

from target import COUNT, SEEDS, Cube, RESULTS, ActionScorer, exclusions, hash_ids
from target_fresh import TOTAL, read_ids
from scorer import score


def audit(size):
    reserved = exclusions(size)
    small = read_ids(RESULTS / f"target_{size}_ids.txt.gz")
    large = read_ids(RESULTS / f"target_{size}_n{TOTAL}_ids.txt.gz")
    assert small == large[:COUNT] and len(small) == COUNT
    assert len(large) == len(set(large)) == TOTAL
    assert reserved.isdisjoint(large)
    cube = Cube(size, 4)
    rng = np.random.default_rng(73350 + size)
    states = [cube.solved.copy()]
    for length in (2, 7, 13):
        states.append(cube.replay(cube.solved, rng.integers(cube.M, size=length)))
    features = cube.features(np.asarray(states))
    checked, maximum = 0, 0.0
    for pattern in ("epoch1", "epoch4", f"n{TOTAL}_epoch1"):
        for method in ("transfer", "scratch"):
            for seed in SEEDS:
                name = f"target_{size}_{method}_{pattern}_seed{seed}.npz"
                model = ActionScorer(59)
                with np.load(RESULTS / name) as weights:
                    model.load_state_dict({"first.weight": torch.from_numpy(weights["w1"].T),
                                           "first.bias": torch.from_numpy(weights["b1"]),
                                           "last.weight": torch.from_numpy(weights["w2"][None])})
                    fast = score(features, weights)
                with torch.no_grad():
                    ref = model(torch.from_numpy(features)).numpy()
                assert np.isfinite(fast).all()
                maximum = max(maximum, float(np.abs(fast-ref).max()))
                checked += 1
    assert maximum < 5e-5 and checked == 18
    for name, ids in ((f"target_{size}_manifest.json", small), (f"target_{size}_n{TOTAL}_manifest.json", large)):
        manifest = json.loads((RESULTS / name).read_text())
        assert manifest["target_sha256"] == hash_ids(ids)
        assert manifest["reserved_sha256"] == hash_ids(sorted(reserved))
    return dict(side=size, unique_small=len(small), unique_large=len(large),
                shared_prefix=len(small), excluded_evaluation_and_prior_states=len(reserved),
                observed_overlap=0, target_checkpoints=checked,
                max_logit_difference=maximum)


if __name__ == "__main__":
    torch.set_num_threads(1)
    out = [audit(size) for size in (2,3,4,5)]
    (RESULTS / "target_audit.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
