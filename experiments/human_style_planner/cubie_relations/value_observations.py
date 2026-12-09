"""Gather pose, single/pair/triple distances for a shared cubie value model."""

import argparse
import itertools
from pathlib import Path
import numpy as np
from observations import TRANS, GOAL_S

TRI = list(itertools.combinations(range(6), 3))
PAIR = list(itertools.combinations(range(6), 2))


def tables():
    all_tables = []
    for shape in [[(j,) for j in range(6)], PAIR, TRI]:
        out = []
        for group in shape:
            ix = np.array(group)
            f = 24 ** np.arange(len(group) - 1, -1, -1)
            base = 24 ** len(group)
            db = np.full(base, 255, np.uint8)
            start = int(GOAL_S[ix] @ f)
            db[start] = 0
            fwd = np.array([start])
            dist = 0
            while len(fwd):
                digits = (fwd[:, None] // f) % 24
                child = np.zeros((len(fwd), 18), np.int32)
                for o, p in enumerate(group):
                    child += f[o] * TRANS[p, :, digits[:, o]]
                add = np.unique(child[db[child] == 255])
                dist += 1
                db[add] = dist
                fwd = add
            out.append(db)
        all_tables.append(np.array(out))
    return all_tables


def state_observations(s, tabs):
    x = [s.astype(np.uint8)]
    for g, t in zip([[(j,) for j in range(6)], PAIR, TRI], tabs):
        f = 24 ** np.arange(len(g[0]) - 1, -1, -1)
        idx = s[:, np.array(g)] @ f
        x.append(t[np.arange(len(g)), idx])
    return np.concatenate(x, axis=1)


def main(a):
    from observations import build
    from prepare import label
    from engine import EDGES, CORNERS, LOCATION

    rng = np.random.default_rng(492820)
    held = set()
    for n in ["train", "additional", "validation", "extra", "official", "fresh"]:
        q = np.load((a.cache if n == "fresh" else a.labels) / f"{n}-labels.npz")
        held.update(v.tobytes() for v in q["s"])
    tabs = tables()
    new = []
    edges = np.array([[LOCATION[0][v] for v in g] for g in EDGES])
    corner = np.array([[LOCATION[5][v] for v in g] for g in CORNERS])
    engine = build()
    sl = []
    ds = []
    while sum(map(len, sl)) < a.n:
        b = min(20000, a.n - sum(map(len, sl)))
        c = edges[
            rng.random((b + 30, 12)).argsort(1)[:, :5], rng.integers(0, 2, (b + 30, 5))
        ]
        k = corner[rng.integers(0, 8, b + 30), rng.integers(0, 3, b + 30)]
        new = []
        for s in np.column_stack([c, k]).astype(np.int32):
            key = s.tobytes()
            if key not in held and (s != GOAL_S).any():
                held.add(key)
                new.append(s)
            if len(new) == b:
                break
        q = label(engine, new)
        sl.append(np.array(new))
        ds.append(q["d"])
        print("extra value training", sum(map(len, sl)), flush=True)
    s = np.concatenate(sl)
    d = np.concatenate(ds)
    np.savez_compressed(a.cache / "value-extra.npz", s=s, d=d.astype(np.uint8))
    for split in [
        "train",
        "additional",
        "validation",
        "extra",
        "official",
        "fresh",
        "value-extra",
    ]:
        q = (
            np.load(a.cache / "value-extra.npz")
            if split == "value-extra"
            else np.load(
                (a.cache if split == "fresh" else a.labels) / f"{split}-labels.npz"
            )
        )
        np.save(a.cache / f"v-{split}.npy", state_observations(q["s"], tabs))
    print("finished value extraction")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--n", type=int, default=400000)
    main(p.parse_args())
