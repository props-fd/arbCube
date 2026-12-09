"""Validate moves, full-sticker geometry, graph features, and the CFOP coordinate map."""

import argparse
import hashlib
from itertools import islice
import json
from pathlib import Path
import sys

import numpy as np

from .puzzle import Cube


def reference_features(cube, state, action):
    goal = cube.solved
    anchor, neighbor = cube.cross_edges(action)
    child = cube.step(state, action)
    degree = np.bincount(cube.edges[0], minlength=len(state))
    votes = np.bincount(cube.edges[0], (state[cube.edges[0]] == state[cube.edges[1]]),
                        minlength=len(state))
    ctx = (2 * votes[anchor] >= degree[anchor]).astype(int)
    def code(other):
        home_anchor = state[anchor] == goal[anchor]
        home_other = other == goal[anchor]
        return np.select([home_anchor & home_other, home_anchor, home_other,
                          state[anchor] == other], [0, 1, 2, 3], default=4)
    pair = 25 * ctx + 5 * code(state[neighbor]) + code(child[neighbor])
    slots = cube.active(action)
    def kind(x):
        return np.select([x == goal[slots], x // 2 == goal[slots] // 2], [0, 1], default=2)
    single = kind(state[slots]) * 3 + kind(child[slots])
    return np.r_[np.bincount(pair, minlength=50) / len(pair),
                 np.bincount(single, minlength=9) / len(single)]


def verify_geo():
    from math import comb
    rng = np.random.default_rng(704321)
    report = []
    for d in (3, 4):
        for n in (2, 3, 4, 5):
            cube = Cube(n, d)
            assert len(cube.solved) == 2 * d * n**(d-1)
            assert cube.M == 2*d*n*comb(d-1, 2)
            ident = np.arange(len(cube.solved))
            edges = cube.edges
            assert np.all(cube.solved[edges[0]] == cube.solved[edges[1]])
            assert np.all(np.abs(cube.pos[edges[0]] - cube.pos[edges[1]]).sum(1) == 2)
            for a, g in enumerate(cube.gather):
                assert np.array_equal(np.sort(g), ident)
                assert np.array_equal(g[g[g[g]]], ident)
                assert np.array_equal(g[cube.gather[cube.inv[a]]], ident)
                assert not np.array_equal(g[g], ident)
                assert not np.array_equal(cube.step(cube.solved, a), cube.solved)
            word = rng.integers(cube.M, size=27)
            state = cube.replay(cube.solved, word)
            rolling = cube.solved
            for a in word:
                rolling = cube.step(rolling, a)
            assert np.array_equal(rolling, state)
            assert np.array_equal(cube.replay(state, cube.inv[word][::-1]), cube.solved)
            ff = cube.features(state)
            for a in range(cube.M):
                np.testing.assert_allclose(ff[a], reference_features(cube, state, a), atol=1.e-7)
            report.append(dict(n=n, d=d, stickers=len(state), moves=cube.M,
                               undirected_edges=edges.shape[1]//2))
    return report


def match_archive(root):
    archive = root / "cubetransfer.zip"
    sha = hashlib.sha256(archive.read_bytes()).hexdigest()
    assert sha == "5bb89a55cfcc1133c61c997a8b1f2d197657c38f4cc08b3b7414174706f683bf"
    sys.path.insert(0, str(archive / "cubetransfer"))
    from cube import Cube as ArchiveCube, PUZZLES

    total = 0
    for d in (3, 4):
        for n in (2, 3, 4, 5):
            name = str(n)*d
            PUZZLES[name] = (n, d)
            old = ArchiveCube(name)
            cube = Cube(n, d)
            table = {(m["axis"], m["layer"], m["plane"]): i for i, m in enumerate(cube.moves)}
            assert np.array_equal(old.solved, cube.solved)
            for m, original in zip(old.moves, old.perm):
                key = (m["axis"], m["layer"], m["plane"])
                assert np.array_equal(cube.perm[table[key]], original)
                total += 1
    return total


def match_cfop(root):
    files = root / "data/raw/cfop-v1/dataset"
    c = Cube(3, 3)
    summary = {}
    for i in (0, 1, 2, 99):
        with (files / f"training.{i}").open() as f:
            lines = (l.strip() for l in f if l.strip())
            pairs = zip(lines, lines)
            count = 0
            for raw, solution in islice(pairs, 24 if i == 0 else 0, 100):
                ids = [a for m in solution.split() for a in c.cfop(m)]
                assert np.array_equal(c.replay(c.cfop_colors(raw), ids), c.solved)
                count += 1
        summary[str(i)] = count
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[3])
    args = parser.parse_args()
    print(json.dumps(dict(geometry=verify_geo(), matched_archive_moves=match_archive(args.repo),
                          independently_replayed_cfop=match_cfop(args.repo)), indent=2))
