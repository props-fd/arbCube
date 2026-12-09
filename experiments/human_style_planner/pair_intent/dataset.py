"""Construct target-pair labels using two consecutive physically verified CFOP annotations."""

import argparse
import gzip
import json
import sys
from collections import Counter, deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from data import cube_graph as cg
from solver import cube

# A view rotation permutes spatial sites. Recover the original colors/pose at any time.
UPRIGHT = {tuple(cg.GOAL[np.argsort(q)][4::9]): q for q in cg.INV}
SPIN = cg.PERMS[21]
SPINS = [np.arange(54)]
for _ in range(3):
    SPINS.append(SPINS[-1][SPIN])
# Place cross below and rotate the target pair into the lower front-right slot.
SLOT_SPINS = []
for slot in range(4):
    wanted = set(cube.CORNERS[4 + slot])
    SLOT_SPINS.append(next(q for q in SPINS if set(q[cube.CORNERS[4]]) == wanted))


def fixed(board):
    return board[UPRIGHT[tuple(board[4::9])]]


def turned_pose(board, cross, q):
    g, colors = cube.ALIGN[cross]
    # Position and color change together, preserving the solved state.
    mapped = colors[board[g]][q]
    return np.argsort(cg.GOAL[q][4::9])[mapped]


def piece_codes(board):
    # Index an oriented corner by the location of its D sticker, and an edge by its F sticker.
    c = board[cube.CORNERS]
    e = board[cube.EDGES]
    cm = (c == 3).any(1) & (c == 1).any(1) & (c == 2).any(1)
    em = (e == 1).any(1) & (e == 2).any(1)
    ci = np.flatnonzero(cm)[0]
    ei = np.flatnonzero(em)[0]
    return int(3 * ci + np.argmax(c[ci] == 3)), int(2 * ei + np.argmax(e[ei] == 2))


def transitions(groups):
    points = groups.reshape(-1)
    return np.argsort(cg.PERMS[:18], axis=1)[:, points].copy()


def pair_distances():
    # Edges and corners occupy separate sticker sets, each with 24 possible directed positions.
    corner = cube.CORNERS.flatten()
    edge = cube.EDGES.flatten()
    c_next = np.array(
        [
            [np.flatnonzero(corner == v)[0] for v in row]
            for row in transitions(cube.CORNERS)
        ]
    )
    e_next = np.array(
        [[np.flatnonzero(edge == v)[0] for v in row] for row in transitions(cube.EDGES)]
    )
    dist = np.full((24, 24), -1, np.int16)
    c, e = piece_codes(cg.GOAL)
    dist[c, e] = 0
    queue = deque([(c, e)])
    while queue:
        c, e = queue.popleft()
        for a, b in zip(c_next[:, c], e_next[:, e]):
            if dist[a, b] == -1:
                dist[a, b] = dist[c, e] + 1
                queue.append((a, b))
    assert np.all(dist >= 0)
    return dist, c_next, e_next


def examples():
    with gzip.open(ROOT / "data/human_trajectories.jsonl.gz", "rt") as f:
        for row in map(json.loads, f):
            if row["split_id"] > 2:
                continue
            a = row["actions"]
            stages = np.array(row["stages"])
            state = cg.apply(cg.GOAL, row["scramble_moves"])
            route = [state]
            for action in a:
                route.append(route[-1][cg.PERMS[action]])
            if not cg.solved(route[-1]):
                raise ValueError(row["id"])
            cross_end = np.flatnonzero(stages == 0)
            if not len(cross_end) or row["stage_origin"][cross_end[-1]] != 0:
                continue
            crossboard = fixed(route[cross_end[-1] + 1])
            crosses = [s for s in cg.FACES if cube.facts(crossboard, s)[0]]
            if len(crosses) != 1:
                continue
            cross = crosses[0]
            for stage in (1, 2, 3):
                ix = np.flatnonzero(stages == stage)
                if not len(ix):
                    continue
                lo, stop = ix[0], ix[-1] + 1
                # Use physical end conditions only to assign a label. Require named stages.
                if (
                    not lo
                    or stages[lo - 1] != stage - 1
                    or max(row["stage_origin"][lo:stop]) != 0
                    or row["stage_origin"][lo - 1] != 0
                ):
                    continue
                left = cube.facts(fixed(route[lo]), cross)
                right = cube.facts(fixed(route[stop]), cross)
                before, after = np.array(left[1]), np.array(right[1])
                target = np.flatnonzero(after & ~before)
                if (
                    not left[0]
                    or not right[0]
                    or len(target) != 1
                    or (before & ~after).any()
                    or (~before).sum() < 2
                ):
                    continue
                physical = [t for t in range(lo, stop) if a[t] < 18]
                for observed in (0, 2):
                    if observed and len(physical) <= observed:
                        continue
                    # Only actions completed at the time of prediction enter the board/history.
                    now = physical[observed - 1] + 1 if observed else lo
                    points = [lo, physical[0] + 1, now] if observed else [lo] * 3
                    states = [fixed(route[t]) for t in points]
                    grip = route[now][4::9]
                    yield (
                        row,
                        stage,
                        cross,
                        lo,
                        now,
                        observed,
                        states,
                        grip,
                        before,
                        int(target[0]),
                    )


def build(out):
    distance, _, _ = pair_distances()
    records, features, oriented = [], [], []
    for row, stage, cross, start, now, obs, states, grip, mask, label in examples():
        # Rows in a four-item choice set share stage and time but represent distinct target pairs.
        codes = []
        for i, q in enumerate(SLOT_SPINS):
            current = [turned_pose(s, cross, q) for s in states]
            ce = [piece_codes(s) for s in current]
            assert (distance[ce[0]] == 0) == mask[i]
            c, e = ce[-1]
            # The current grip's color-to-room mapping after target alignment.
            g, colors = cube.ALIGN[cross]
            inv_spin = np.argsort(cg.GOAL[q][4::9])
            role_grip = inv_spin[colors[grip]]
            codes.append(
                [
                    *(v for pair in ce for v in pair),
                    *role_grip,
                    *(int(distance[t]) for t in ce),
                    *(int(x != y) for x, y in zip(ce[0], ce[1])),
                    *(int(x != y) for x, y in zip(ce[1], ce[2])),
                ]
            )
        features.append(codes)
        oriented.append(cube.align(states[-1], cross))
        records.append(
            dict(
                id=row["id"],
                athlete=row["athlete"],
                key=row["symmetry_key"],
                split=row["split_id"],
                stage=stage,
                cross=cross,
                start=int(start),
                now=int(now),
                observed=obs,
                label=label,
                available=(~mask).tolist(),
            )
        )
    meta = {k: np.array([r[k] for r in records]) for k in records[0]}
    for key in ("athlete", "key"):
        folds = [set(meta[key][meta["split"] == s]) for s in range(3)]
        assert all(folds[i].isdisjoint(folds[j]) for i, j in [(0, 1), (0, 2), (1, 2)])
    np.savez_compressed(
        out,
        **meta,
        features=np.array(features, dtype=np.uint8),
        board=np.array(oriented, dtype=np.uint8),
    )
    print(dict(Counter((r["split"], r["observed"]) for r in records)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args().out)
