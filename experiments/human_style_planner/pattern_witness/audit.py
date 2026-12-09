"""Check every five-piece projection against independently verified four- and six-piece distances."""

import argparse
import json
from pathlib import Path
import numpy as np
from bank import HERE, open_bank, features
from engine import TRANS, GOAL_S, build, features as four
from prepare import label


def run(a):
    bank = open_bank(a.cache)
    lib = build()
    raw = np.load(a.cache / "validation-labels.npz")
    s = raw["s"]
    truth = raw["d"]
    f = features(bank, s)
    # Second move followed by its inverse is excluded, but the full root projection is recovered
    # from the preceding move's successor on each independently replayed first turn.
    assert np.all(f[:, :, 0].max(-1) <= truth[:, None] + 1)
    examples = np.random.default_rng(189).choice(len(s), 256, replace=False)
    child = TRANS[
        np.arange(6)[None, None, :], np.arange(18)[None, :, None], s[examples, None, :]
    ]
    four_x = four(lib, child.reshape(-1, 6))[:, 18].reshape(len(examples), 18, 15)
    assert np.all(f[examples, :, 0].max(-1) >= four_x.max(-1))
    # Gather exact six-piece distances for a random first turn on each sampled state.
    q = np.arange(len(examples))
    m = np.random.default_rng(501).integers(18, size=len(examples))
    labels = label(lib, child[q, m])
    assert np.all(f[examples, m, 0].max(1) <= labels["d"])
    # Verify each table is exactly the corresponding goal at depth zero, and Bellman condition holds.
    first = TRANS[np.arange(6)[None, :], np.arange(18)[:, None], GOAL_S[None, :]]
    positions = features(bank, first)
    inverse = 3 * (np.arange(18) // 3) + (2 - np.arange(18) % 3)
    assert np.all(positions[np.arange(18), inverse, 0] == 0)
    # For every sampled first successor, the original first turn or a further turn on its face may undo it.
    child_all = features(bank, child[q, m])
    old = f[examples, m, 0]
    mn = child_all[:, :, 0].min(1)
    assert np.all(np.where(old == 0, mn >= 0, mn == old - 1))
    result = dict(
        checked_states=len(s),
        independent_exact_successors=len(examples),
        five_piece_bellman_equalities=int(old.size),
        four_piece_dominance_checks=int(four_x.shape[0] * 18),
        goal_checks=int(positions[np.arange(18), inverse, 0].size),
    )
    (a.out / "pattern_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    run(p.parse_args())
