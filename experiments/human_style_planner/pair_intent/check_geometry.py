"""Independently audit frame normalization, target permutations and 18 proposed turns on human cases."""

import argparse
from pathlib import Path

import numpy as np

from dataset import (
    SLOT_SPINS,
    cg,
    cube,
    fixed,
    pair_distances,
    piece_codes,
    turned_pose,
)


def audit(data, count):
    from foresight import query_inputs

    d = np.load(data)
    boards, history = query_inputs(d)
    rng = np.random.default_rng(7592)
    rows = rng.choice(len(boards), size=min(count, len(boards)), replace=False)
    dist, c_next, e_next = pair_distances()
    checked = 0
    for i in rows:
        b, cross = boards[i], d["cross"][i]
        assert np.array_equal(cube.align(fixed(b), cross), d["board"][i])
        for slot, spin in enumerate(SLOT_SPINS):
            c, e = piece_codes(turned_pose(fixed(b), cross, spin))
            assert [c, e] == list(d["features"][i, slot, 4:6])
            assert int(dist[c, e]) == d["features"][i, slot, 14]
            for label, perm in enumerate(cg.PERMS[:18]):
                physical = int(b[4::9][label // 3])
                role = np.argsort(cg.GOAL[spin][4::9])[cube.ALIGN[cross][1][physical]]
                move = 3 * int(role) + label % 3
                actual = piece_codes(turned_pose(fixed(b[perm]), cross, spin))
                assert actual == (c_next[move, c], e_next[move, e])
                checked += 1
    print(
        f"{len(rows)} current observations, {checked} proposed pair transitions verified."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--count", type=int, default=96)
    a = p.parse_args()
    audit(a.data, a.count)
