"""Independently replay held-out recorded pair labels and first-turn candidate states."""

import argparse
import gzip
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

FACES = "URFDLB"
RINGS = dict(U="FLBR", R="UBDF", F="URDL", D="FRBL", L="UFDB", B="ULDR")
CORNERS = ["URF", "UFL", "ULB", "UBR", "DFR", "DLF", "DBL", "DRB"]
EDGES = ["UR", "UF", "UL", "UB", "DR", "DF", "DL", "DB", "FR", "FL", "BL", "BR"]


def rotate(side, face, n):
    ring = RINGS[face]
    return ring[(ring.index(side) + n) % 4] if side in ring else side


def setup():
    stickers = [
        (frozenset(p), s)
        for n in (1, 2, 3)
        for p in combinations(FACES, n)
        if not any(set(q) <= set(p) for q in ("UD", "RL", "FB"))
        for s in p
    ]
    moves = []
    for axis in FACES + "xyz":
        face = {"x": "R", "y": "U", "z": "F"}.get(axis, axis)
        for n in (1, 2, 3):
            perm = list(range(54))
            for i, (piece, side) in enumerate(stickers):
                if axis in "xyz" or face in piece:
                    end = frozenset(rotate(f, face, n) for f in piece)
                    perm[stickers.index((end, rotate(side, face, n)))] = i
            moves.append(perm)
    return stickers, moves


def main(a):
    sys.path.insert(0, str(a.project / "intent_graph"))
    from features import cube  # Uses only the published target-slot name convention.

    raw, actions = dict(np.load(a.choices)), dict(np.load(a.actions))
    split = (
        (raw["split"] == 2)
        & (raw["observed"] == 0)
        & ~np.isin(raw["cross"], list("UD"))
    )
    records = {}
    for i in np.flatnonzero(split):
        records.setdefault(raw["id"][i], []).append(i)
    table = {
        (id_, s, k): (int(st), int(m))
        for id_, s, k, st, m, step, sp in zip(
            *(
                actions[v]
                for v in ["id", "stage", "slot", "state", "target", "step", "split"]
            )
        )
        if step == 0 and sp == 2
    }
    stickers, moves = setup()

    def play(board, move):
        return tuple(board[i] for i in moves[move])

    goal = tuple(side for _, side in stickers)
    centers = [stickers.index((frozenset(f), f)) for f in FACES]

    def board_in_color_frame(board):
        frame = dict(zip(FACES, (board[i] for i in centers)))
        return {
            (frozenset(frame[f] for f in p), frame[s]): c
            for (p, s), c in zip(stickers, board)
        }

    def solved_piece(board, p):
        return all(board[frozenset(p), s] == s for s in p)

    def pose(board, view):
        state = board_in_color_frame(board)
        canonical = {
            (frozenset(view[f] for f in p), view[s]): view[c]
            for (p, s), c in state.items()
        }

        def coord(types, identity, anchor):
            for i, piece in enumerate(types):
                col = [canonical[frozenset(piece), s] for s in piece]
                if set(col) == set(identity):
                    return i * len(piece) + col.index(anchor)
            raise AssertionError(identity)

        return 24 * coord(CORNERS, "DFR", "D") + coord(EDGES, "FR", "F")

    count = 0
    turns = 0
    exact_available = 0
    with gzip.open(a.project / "data/human_trajectories.jsonl.gz", "rt") as f:
        for row in map(json.loads, f):
            if row["id"] not in records:
                continue
            board = goal
            for m in row["scramble_moves"]:
                board = play(board, m)
            route = [board]
            for m in row["actions"]:
                route.append(play(route[-1], m))
            assert all(
                solved_piece(board_in_color_frame(route[-1]), p)
                for p in EDGES + CORNERS
            )
            for i in records[row["id"]]:
                stage = raw["stage"][i]
                cross = raw["cross"][i]
                start = raw["start"][i]
                idx = np.flatnonzero(np.array(row["stages"]) == stage)
                assert start == idx[0]
                left, right = map(
                    board_in_color_frame, [route[start], route[idx[-1] + 1]]
                )
                goals = [cube.pairname(j, cross) for j in range(4)]

                def present(b, p):
                    return solved_piece(b, p) and solved_piece(b, cross + p)

                mask = np.array([not present(left, p) for p in goals])
                assert list(mask) == list(raw["available"][i])
                assert [
                    j for j, p in enumerate(goals) if mask[j] and present(right, p)
                ] == [raw["label"][i]]
                count += 1
                exact_available += int(mask.sum())
                t = next(k for k in idx if row["actions"][k] < 18)
                m = row["actions"][t]
                physical_face = route[t][centers[m // 3]]
                for j, p in enumerate(goals):
                    # Map the physical cross and the two sides of this target slot onto D,F,R.
                    # The order of a displayed pair name is not guaranteed to be F then R.
                    side_options = [(p[0], p[1]), (p[1], p[0])]
                    for front, right_face in side_options:
                        if rotate(front, cross, 1) == right_face:
                            break
                    else:
                        raise AssertionError(p)
                    opposite = {
                        "U": "D",
                        "D": "U",
                        "R": "L",
                        "L": "R",
                        "F": "B",
                        "B": "F",
                    }
                    view = {
                        cross: "D",
                        front: "F",
                        right_face: "R",
                        opposite[cross]: "U",
                        opposite[front]: "B",
                        opposite[right_face]: "L",
                    }
                    if (row["id"], stage, j) not in table:
                        continue
                    st, turn = table[row["id"], stage, j]
                    assert pose(route[start], view) == st, (
                        row["id"],
                        stage,
                        j,
                        cross,
                        p,
                        view,
                        st,
                        pose(route[start], view),
                    )
                    assert FACES.index(view[physical_face]) * 3 + m % 3 == turn
                    turns += 1
    result = dict(
        source="original human action logs",
        independent="54 symbolic facelets, face adjacency cycles, and original grip rotations. Uses project slot-name convention only.",
        natural_held_out_stages=count,
        candidate_pairs_at_risk=exact_available,
        goal_conditioned_first_turns_replayed=turns,
        verified=True,
    )
    assert turns == 4 * count
    a.out.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for opt in ["project", "choices", "actions", "out"]:
        p.add_argument("--" + opt, type=Path, required=True)
    main(p.parse_args())
