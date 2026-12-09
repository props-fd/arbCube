"""Replay sampled physical observations, verify the trigger graph, and verify full plans."""

import argparse
import gzip
import json
from pathlib import Path
import numpy as np
from features import (
    HERE,
    ROOT,
    cube,
    cg,
    macro_graph,
    pair_distances,
    piece_codes,
    turned_pose,
    SLOT_SPINS,
    fixed,
)


def check(args):
    trans, dist, cost = macro_graph()
    targets = np.arange(576)
    assert (np.sort(trans, axis=0) == targets[:, None]).all()
    assert ((dist[0, trans].astype(int) + cost) >= dist[0, :, None]).all()
    c0, e0 = piece_codes(cg.GOAL)
    assert (dist[:, c0 * 24 + e0] == 0).all()
    data = np.load(args.actions)
    _, ct, et = pair_distances()
    ids = data["id"]
    slots = data["slot"]
    turns = data["target"]
    state = data["state"]
    stages = data["stage"]
    steps = data["step"]
    take = np.random.default_rng(625).choice(len(ids), 512, replace=False)
    by = {}
    for i in take:
        by.setdefault(str(ids[i]), []).append(i)
    with gzip.open(ROOT / "data/human_trajectories.jsonl.gz", "rt") as f:
        for row in map(json.loads, f):
            if row["id"] not in by:
                continue
            route = [cg.apply(cg.GOAL, row["scramble_moves"])]
            for move in row["actions"]:
                route.append(route[-1][cg.PERMS[move]])
            j = np.flatnonzero(np.asarray(row["stages"]) == 0)[-1]
            cross = next(c for c in cube.FACES if cube.facts(fixed(route[j + 1]), c)[0])
            for i in by[row["id"]]:
                which = np.flatnonzero(
                    (np.asarray(row["stages"]) == stages[i])
                    & (np.asarray(row["actions"]) < 18)
                )
                k = which[steps[i]]
                nc, ne = piece_codes(
                    turned_pose(fixed(route[k + 1]), cross, SLOT_SPINS[slots[i]])
                )
                c, e = divmod(state[i], 24)
                a = turns[i]
                assert (ct[a, c], et[a, e]) == (nc, ne)
    count = 0
    with gzip.open(HERE / "results/full_solutions.jsonl.gz", "rt") as f:
        for r in map(json.loads, f):
            assert np.array_equal(
                cg.apply(cg.GOAL, r["scramble"] + r["moves"]), cg.GOAL
            )
            count += 1
    assert count == 240
    print(
        f"Verified 15,552 legal state transitions, {len(take)} labeled human turns, {count} entire solves."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actions", required=True, type=Path)
    check(p.parse_args())
