"""Evaluate cube automorphisms directly from board keys, without knowing solution paths."""

from pathlib import Path
import numpy as np
from functools import lru_cache
import sys

INV = np.array([2, 1, 0, 5, 4, 3])
SWAP = np.array([3, 4, 5, 0, 1, 2])
MAP = [np.arange(6), SWAP, INV, SWAP[INV]]
G_SWAP = np.array([0, 2, 1, 3], "u1")
HERE = Path(__file__).resolve().parent


def complete_maps(drill):
    sys.path.insert(0, str(drill))
    from prepare import transitions

    transitions(drill.parent)
    from cube import CORNERS, EDGES, MOVES, TILES

    per_type = []
    for pieces in (CORNERS, EDGES):
        pos = sorted(map(int, pieces.ravel()))
        idx = {v: i for i, v in enumerate(pos)}
        tr = np.array([[idx[v] for v in perm[pos]] for perm in np.argsort(MOVES[:6])])
        active = np.asarray(
            [
                [idx[int(p)] for p in piece]
                for piece in pieces
                if any(np.any(MOVES[m, piece] != piece) for m in range(6))
            ]
        )
        lookup = np.full(24, -1)
        ori = np.full(24, -1)
        for i, row in enumerate(active):
            lookup[row] = i
            ori[row] = np.arange(len(row))
        per_type.append((pos, active, tr, lookup, ori))
    output = {}
    for mi, mm in enumerate(MAP):

        def transform_vec(v):
            x, y, z = v
            if mi % 2:
                x, y = y, x
            if mi in (1, 2):
                z = -z
            return (x, y, z)

        perm = [TILES.index((transform_vec(x), transform_vec(n))) for x, n in TILES]
        for k, (pos, active, tr, lookup, ori) in enumerate(per_type):
            out = np.array([pos.index(perm[p]) for p in pos])
            assert all(np.array_equal(out[tr[m]], tr[mm[m], out]) for m in range(6))
            output[f"map_{mi}_{k}"] = out
            output[f"active_{k}"] = active
            output[f"lookup_{k}"] = lookup
            output[f"ori_{k}"] = ori
    np.savez(HERE / "maps.npz", **output)


@lru_cache(maxsize=1)
def load_maps():
    with np.load(HERE / "maps.npz") as data:
        return {k: data[k] for k in data.files}


def transform_all(keys):
    z = load_maps()
    n = len(keys)
    results = np.zeros((4, n), "u8")
    keys = np.asarray(keys, "u8")
    offset = 0
    for k in (0, 1):
        active = z[f"active_{k}"]
        typ = active.shape[1]
        lookup = z[f"lookup_{k}"]
        ori = z[f"ori_{k}"]
        count = len(active)
        shifts = 5 * np.arange(offset, offset + count - 1, dtype="u8")
        positions = ((keys[:, None] >> shifts) & 31).astype("u1")
        occupied = lookup[positions]
        orient = ori[positions]
        last = count * (count - 1) // 2 - occupied.sum(1)
        twist = (-orient.sum(1)) % typ
        slots = np.column_stack((occupied, last))
        turns = np.column_stack((orient, twist))
        for mi in range(4):
            mapping = z[f"map_{mi}_{k}"]
            new_goal = mapping[active[:, 0]]
            # Select the source sticker relabeled into the canonical reference sticker
            # at each new cubie's home. The same cyclic offset holds after any move.
            destslots = lookup[new_goal]
            inv_perm = np.argsort(destslots)[:-1]
            source_reference = np.argmax(
                mapping[active] == active[destslots, 0, None], axis=1
            )
            actual = active[slots, (turns + source_reference) % typ]
            pos = mapping[actual][:, inv_perm].astype("u8")
            results[mi] |= (pos << shifts).sum(1, dtype="u8")
        offset += count - 1
    return results


if __name__ == "__main__":
    from budget_symmetry import images

    drill = Path(sys.argv[1])
    complete_maps(drill)
    z = np.load(drill / "dataset/validation.npz")
    y = images(z, drill)
    g = transform_all(z["board"])
    for i, (a, b) in enumerate(zip(y, g)):
        print(i, np.sum(a == b), "/", len(a))
    assert all(np.array_equal(a, b) for a, b in zip(y, g))
