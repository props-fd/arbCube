"""Exact reverse breadth-first search on full two-face cube states and component pattern tables."""

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import sys
import subprocess
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
D = np.ctypeslib.ndpointer
UINT = D(dtype=np.uint8, flags="C_CONTIGUOUS")
KEY = D(dtype=np.uint64, flags="C_CONTIGUOUS")
INT = D(dtype=np.int32, flags="C_CONTIGUOUS")


def transitions(root):
    sys.path[:0] = [str(root / "solver"), str(root / "cross_transfer")]
    from cube import CORNERS, EDGES, MOVES

    groups, roots = [], []
    for pieces in (CORNERS, EDGES):
        positions = sorted(int(v) for v in pieces.ravel())
        lookup = {val: i for i, val in enumerate(positions)}
        trans = np.array(
            [[lookup[v] for v in perm[positions]] for perm in np.argsort(MOVES[:6])],
            np.int32,
        )
        active = [
            lookup[int(piece[0])]
            for piece in pieces
            if any(np.any(MOVES[m, piece] != piece) for m in range(6))
        ]
        assert len(active) == (6 if pieces is CORNERS else 7)
        groups.extend([trans] * (len(active) - 1))
        roots.extend(active[:-1])
    return np.array(groups, np.int32), np.array(roots, np.int32)


def lib(root):
    source = HERE / "restriction.cpp"
    name = hashlib.sha256(source.read_bytes()).hexdigest()[:14]
    binary = Path(tempfile.gettempdir()) / f"cube-restriction-{name}.so"
    if not binary.exists():
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(source),
                "-o",
                str(binary),
            ],
            check=True,
        )
    b = C.CDLL(str(binary))
    b.setup_rules.argtypes = [INT, INT, C.c_int]
    b.collect.argtypes = [KEY, UINT]
    b.observation.argtypes = [KEY, C.c_int, UINT, UINT]
    b.solve_board.argtypes = [C.c_uint64, C.c_int, UINT]
    b.setup_rules(*transitions(root), 13)
    return b


def main(root, cache):
    p = json.loads((HERE / "protocol.json").read_text())
    rng = np.random.default_rng(p["seed"])
    bank = lib(root)
    n = bank.count_boards()
    keys = np.empty(n, np.uint64)
    depth = np.empty((n, 4), np.uint8)
    keep = bank.collect(keys, depth)
    order = np.argsort(keys[:keep])
    keys = keys[order]
    depth = depth[order]
    groups = {name: [] for name in p["boards_per_depth"]}
    available = {}
    for d in range(7, 12):
        ix = rng.permutation(np.flatnonzero(depth[:, 3] == d))
        available[d] = len(ix)
        # If a stratum is too small, assign equal proportions without duplication.
        start = 0
        for name, wanted in p["boards_per_depth"].items():
            sz = min(
                wanted, int(wanted * len(ix) / sum(p["boards_per_depth"].values()))
            )
            groups[name].extend(ix[start : start + sz])
            start += sz
    cache.mkdir(exist_ok=True, parents=True)
    from cube import GOAL, apply

    inverse = np.array([2, 1, 0, 5, 4, 3])
    for name, ix in groups.items():
        rows = rng.permutation(ix)
        boards = keys[rows]
        n = len(boards)
        x = np.empty((n, 4, 6, 7, 2), np.uint8)
        y = np.empty((n, 4, 6), np.uint8)
        bank.observation(boards, n, x, y)
        assert y.any(2).all()
        routes = np.full((n, 4, 16), 255, np.uint8)
        for i, s in enumerate(boards):
            for g in range(4):
                length = bank.solve_board(int(s), g, routes[i, g])
                assert length == depth[rows[i], g]
            # Reconstruct the underlying full board from the open grammar route, then
            # verify that each restricted route solves every sticker on that same board.
            scr = inverse[routes[i, 3, : depth[rows[i], 3]][::-1]]
            state = apply(GOAL, scr)
            for g in range(4):
                moves = routes[i, g, : depth[rows[i], g]]
                assert all(m % 3 != 1 or g & (1 << (int(m) // 3)) for m in moves)
                assert np.array_equal(apply(state, moves), GOAL)
        np.savez_compressed(
            cache / f"{name}.npz", board=boards, d=depth[rows], x=x, y=y, routes=routes
        )
        print(name, n, available, flush=True)
    (cache / "strata.json").write_text(json.dumps(available, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, default=HERE.parent)
    ap.add_argument("--cache", type=Path, required=True)
    args = ap.parse_args()
    main(args.root, args.cache)
