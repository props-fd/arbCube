"""Independently audit distances and *all* optimal first turns using reverse BFS."""

import ctypes
import json
import numpy as np
from engine import HERE, GOAL_S, TRANS, build


def main():
    lib = build()
    start = tuple(GOAL_S.tolist())
    dist = {start: 0}
    frontier = [start]
    for level in range(1, 5):
        following = []
        for old in frontier:
            children = TRANS[
                np.arange(6)[:, None], np.arange(18), np.array(old)[:, None]
            ].T
            for child in children:
                key = tuple(child.tolist())
                if key not in dist:
                    following.append(key)
                    dist[key] = level
        frontier = following
    rng = np.random.default_rng(784)
    sample = [start] + [
        tuple(int(t) for t in x)
        for x in rng.choice(np.array(list(dist)), size=2000, replace=False)
    ]
    expected_counts = []
    for key in sample:
        state = np.array(key, np.int32)
        children = TRANS[np.arange(6)[:, None], np.arange(18), state[:, None]].T
        expected = [
            dist.get(tuple(child.tolist()), 99) == dist[key] - 1 for child in children
        ]
        observed = np.zeros(18, np.uint8)
        counter = ctypes.c_uint64()
        got = lib.labels(state, observed, ctypes.byref(counter))
        assert got == dist[key] and np.array_equal(observed, expected)
        expected_counts.append(sum(expected))
    result = {
        "independent_bfs_depth": 4,
        "distinct_bfs_states": len(dist),
        "sampled_verified_labels": len(sample),
        "seed": 784,
        "verified_entire_action_set": True,
    }
    (HERE / "results/oracle_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
