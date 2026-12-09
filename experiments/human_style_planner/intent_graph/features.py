"""Legal insertion-trigger graph and causal piece tracks for human pair choice."""

import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
from scipy.sparse.csgraph import dijkstra

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "pair_intent"))
from dataset import (
    SLOT_SPINS,
    cg,
    cube,
    fixed,
    pair_distances,
    piece_codes,
    turned_pose,
)


def macro_graph():
    """Build transitions of each oriented pair for cross-preserving three-turn triggers."""
    _, c_next, e_next = pair_distances()
    macros = [(i,) for i in range(3)]
    for f in (1, 2, 4, 5):
        for p in (0, 2):
            for u in range(3):
                macros.append((3 * f + p, u, 3 * f + 2 - p))
    states = np.arange(576)
    destination = []
    cost = []
    damage = []
    for seq in macros:
        c, e = states // 24, states % 24
        perm = np.arange(54)
        for a in seq:
            c, e = c_next[a, c], e_next[a, e]
            perm = perm[cg.PERMS[a]]
        destination.append(c * 24 + e)
        cost.append(len(seq))
        b = cg.GOAL[perm]
        assert cube.facts(b, "D")[0]
        damage.append(np.array([not x for x in cube.facts(b, "D")[1]], bool))
    trans = np.asarray(destination).T.copy()
    assert np.all(np.sort(trans, axis=0) == states[:, None])
    target_c, target_e = piece_codes(cg.GOAL)
    target = target_c * 24 + target_e
    dist = []
    for mask in range(16):
        allowed = ~(np.asarray(damage) & ((mask & (1 << np.arange(4))) != 0)).any(1)
        # Multiple triggers can have the same projected transition, so minimize their costs.
        edges = np.full((576, 576), np.inf, dtype=np.float32)
        for col in np.flatnonzero(allowed):
            np.minimum.at(edges, (states, trans[:, col]), cost[col])
        np.fill_diagonal(edges, 0)
        # Inverse of each macro is present at the same cost.
        d = dijkstra(edges, directed=False, indices=target)
        dist.append(np.minimum(d, 18))
    return trans, np.asarray(dist, dtype=np.uint8), np.asarray(cost)


def make_slot_map():
    return np.array(
        [
            [
                next(
                    k
                    for k in range(4)
                    if set(spin[cube.CORNERS[4 + k]]) == set(cube.CORNERS[4 + j])
                )
                for j in range(4)
            ]
            for spin in SLOT_SPINS
        ]
    )


def historical_points(actions, start):
    prev = [i + 1 for i in range(start) if actions[i] < 18]
    return [prev[-(k + 1)] if len(prev) > k else 0 for k in (4, 2, 1)]


def prepare(d, outfile):
    by_id = {}
    for i, key in enumerate(d["id"]):
        by_id.setdefault(str(key), []).append(i)
    result = np.zeros((len(d["id"]), 4, 6), np.int16)
    with gzip.open(ROOT / "data/human_trajectories.jsonl.gz", "rt") as f:
        for row in map(json.loads, f):
            indices = by_id.get(row["id"])
            if not indices:
                continue
            a = row["actions"]
            route = [cg.apply(cg.GOAL, row["scramble_moves"])]
            for m in a:
                route.append(route[-1][cg.PERMS[m]])
            for i in indices:
                lo = int(d["start"][i])
                unique = historical_points(a, lo)
                cross = d["cross"][i]
                for j, q in enumerate(SLOT_SPINS):
                    for k, t in enumerate(unique):
                        c, e = piece_codes(turned_pose(fixed(route[t]), cross, q))
                        result[i, j, k] = c * 24 + e
    old = d["features"][..., :6].reshape(-1, 4, 3, 2)
    result[:, :, -3:] = old[:, :, :, 0].astype(int) * 24 + old[:, :, :, 1]
    np.save(outfile, result)
    print("prepared causal tracks", result.shape, flush=True)


def literal_history(prefix, cross):
    points = historical_points(prefix, len(prefix))
    views = [cg.apply(cg.GOAL, prefix[:k]) for k in points + [len(prefix)] * 3]
    return np.array(
        [
            [
                np.dot(piece_codes(turned_pose(fixed(x), cross, q)), [24, 1])
                for x in views
            ]
            for q in SLOT_SPINS
        ]
    )


def observed_features(track, raw, mask, graph):
    trans, dist, cost = graph
    perm = make_slot_map()
    maskid = ((~mask[:, None, :]).astype(np.uint8) * (1 << perm[None, :, :])).sum(2)
    pose = raw[..., 6:12]  # held face center color, in canonical target frame
    visible = np.argsort(pose, axis=2)
    c, e = track // 24, track % 24
    geom = []
    norm_c = cube.CORNERS.reshape(-1) // 9
    norm_e = cube.EDGES.reshape(-1) // 9
    cfaces = cube.CORNERS // 9
    efaces = cube.EDGES // 9
    held_vis = np.array([1.0, 0.75, 1.0, 0.0, 0.10, 0.0], dtype=np.float32)
    # For every candidate, score how many stickers and which target stickers are visible in the actual held frame.
    for codes, faces, one, denom in [(c, cfaces, norm_c, 3), (e, efaces, norm_e, 2)]:
        physical_faces = faces[codes // denom]
        held = np.take_along_axis(visible[:, :, None, :], physical_faces, axis=-1)
        reference = np.take_along_axis(
            visible[:, :, None, :], one[codes][..., None], axis=-1
        )[..., 0]
        geom.extend([held_vis[held].sum(-1) / denom, held_vis[reference]])
    history = dist[maskid[:, :, None], track] / 12
    any_dist = dist[0, track] / 12
    no = np.broadcast_to(np.array([0, 1, 2, 3]) / 3, (len(raw), 4))
    stats = [
        history,
        any_dist,
        *(x for x in geom),
        (np.diff(c, axis=2) != 0),
        (np.diff(e, axis=2) != 0),
        raw[..., 12:15] / 6,
        mask.sum(1)[:, None, None].repeat(4, axis=1) / 4.0,
        no[..., None],
    ]
    return np.ascontiguousarray(np.concatenate(stats, -1), dtype=np.float32), maskid


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    prepare(np.load(a.data), a.output)
