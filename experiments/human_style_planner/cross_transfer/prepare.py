"""Generate optimal move sets for independent extended-cross states."""

import argparse
import ctypes
import json
from time import monotonic
from pathlib import Path
import numpy as np
from engine import HERE, build, features, from_moves


def examples(n, seed):
    rng = np.random.default_rng(seed)
    states = {}
    while len(states) < n:
        seq = rng.integers(0, 18, size=rng.integers(7, 27))
        s = from_moves(seq)
        states[s.tobytes()] = s
    return list(states.values())


def label(lib, states):
    y = np.zeros((len(states), 18), np.uint8)
    d = []
    work = 0
    t = monotonic()
    for i, s in enumerate(states):
        count = ctypes.c_uint64()
        d.append(lib.labels(s, y[i], ctypes.byref(count)))
        assert d[-1] >= 0 and (d[-1] == 0 or y[i].any())
        work += count.value
        if i and i % 10000 == 0:
            print(i, round(monotonic() - t, 1), flush=True)
    return {
        "s": np.array(states),
        "x": features(lib, states),
        "y": y,
        "d": np.array(d),
        "teacher_expansions": work,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=int, default=70000)
    p.add_argument("--dev", type=int, default=4000)
    p.add_argument("--cache", type=Path, required=True)
    a = p.parse_args()
    a.cache.mkdir(parents=True, exist_ok=True)
    lib = build()
    public = [
        json.loads(l)
        for l in (HERE.parent / "data/wca_benchmark.jsonl").read_text().splitlines()
    ]
    official = [from_moves(r["scramble_moves"]) for r in public]
    assert len(set(s.tobytes() for s in official)) == len(official)
    held = {s.tobytes() for s in official}
    for split, n, seed in [("validation", a.dev, 20108), ("train", a.train, 7712)]:
        sample = [s for s in examples(n + 250, seed) if s.tobytes() not in held][:n]
        assert len(sample) == n
        held.update(s.tobytes() for s in sample)
        z = label(lib, sample)
        np.savez_compressed(a.cache / f"{split}.npz", **z)
        print(split, len(sample), np.bincount(z["d"]), flush=True)
    z = label(lib, official)
    np.savez_compressed(a.cache / "official.npz", **z)
    print("official", len(official), np.bincount(z["d"]), flush=True)


if __name__ == "__main__":
    main()
