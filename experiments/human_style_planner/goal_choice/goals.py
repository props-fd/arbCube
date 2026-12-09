"""Evaluate all 24 cross-and-first-pair choices as rotated versions of a fixed six-piece target."""

import argparse
import ctypes
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / "cross_transfer"), str(ROOT / "solver")]
from engine import build, features, from_moves, TRANS, GOAL_S
from train import Model
from cube import FRAMES, GOAL, EDGES, CORNERS, apply, parse, display, FACES
from planner import Oracle, PolicyScore, search
from scipy.stats import rankdata

# Rotation q gathers old sticker locations into the held view, with centers supplying the face map.
MAP = np.array(
    [3 * GOAL[q][4::9][np.arange(18) // 3] + np.arange(18) % 3 for q in FRAMES]
)
INV = MAP.argsort(1)
TARGET = np.r_[EDGES[4:8].flatten(), EDGES[8], CORNERS[4]]
assert len({tuple(sorted(q[TARGET])) for q in FRAMES}) == 24


def start_rows(path):
    return [json.loads(t) for t in path.read_text().splitlines()]


def draw(n, seed):
    rng = np.random.default_rng(seed)
    return [
        dict(
            id=f"synthetic-{seed}-{j}",
            scramble_moves=rng.integers(18, size=rng.integers(10, 28)).tolist(),
        )
        for j in range(n)
    ]


def states(moves):
    out = np.tile(GOAL_S, (24, 1))
    for a in moves:
        out = TRANS[np.arange(6)[None, :], INV[:, a, None], out]
    return out


def layout(a):
    # All models use the same current and successor four-piece pattern distances.
    current = a[:, :, 18, :]
    successor = a[:, :, :18, :]
    hardest = successor.max(-1)
    return np.stack(
        [
            current.max(-1),
            current.mean(-1),
            current.std(-1),
            np.min(hardest, -1),
            hardest.mean(-1),
            hardest.std(-1),
            np.min(successor.mean(-1), -1),
            np.mean(hardest == hardest.min(-1, keepdims=True), -1),
        ],
        -1,
    )


def extract(lib, rows, label=True):
    s = np.stack([states(r["scramble_moves"]) for r in rows])
    array = features(lib, s.reshape(-1, 6)).reshape(len(rows), 24, 19, 15)
    targets = np.full(s.shape[:2], 255, np.uint8)
    if label:
        for i, scr in enumerate(s):
            for k, state in enumerate(scr):
                out = np.zeros(18, np.uint8)
                work = ctypes.c_uint64()
                targets[i, k] = lib.labels(
                    np.ascontiguousarray(state), out, ctypes.byref(work)
                )
            if i and i % 2000 == 0:
                print(i, "exact target sets", flush=True)
    return s, array, targets


def prepare(args):
    a = build()
    args.cache.mkdir(exist_ok=True, parents=True)
    human = start_rows(ROOT / "data/wca_benchmark.jsonl")
    test = start_rows(ROOT / "data/wca_pretraining.jsonl")
    used = set()
    for group, rows in [
        ("official", human),
        ("large", test),
        ("validation", draw(args.val + 50, 224385)),
        ("train", draw(args.train + 50, 224384)),
    ]:
        unique = []
        need = dict(
            official=len(human), large=args.test, validation=args.val, train=args.train
        )[group]
        for r in rows:
            key = min(
                np.asarray(s, dtype=np.int32).tobytes()
                for s in states(r["scramble_moves"])
            )
            if key in used:
                continue
            used.add(key)
            unique.append(r)
            if len(unique) == need:
                break
        assert len(unique) == need
        ss, x, y = extract(a, unique)
        np.savez_compressed(
            args.cache / f"{group}.npz",
            states=ss,
            x=x,
            d=y,
            ids=[r["id"] for r in unique],
            competitions=[r.get("competition_id", r["id"]) for r in unique],
        )
        print(group, len(unique), "exact", float(y.min(1).mean()), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--train", type=int, default=4000)
    p.add_argument("--val", type=int, default=640)
    p.add_argument("--test", type=int, default=1600)
    prepare(p.parse_args())
