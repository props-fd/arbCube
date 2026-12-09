"""Build route-state training pairs and keep all evaluated cube symmetry orbits out of training."""

import argparse
import ctypes as C
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np


def generate(drill, out):
    drill = drill.resolve()
    out.mkdir(parents=True, exist_ok=True)
    perf = drill / "performance"
    sys.path[:0] = list(map(str, [drill, perf / "macro", perf / "mixed"]))
    import prepare
    from features import extractor
    from transforms import transform_all

    source = Path(__file__).with_name("samples.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        libpath = Path(tmp) / "paths.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-shared",
                "-fPIC",
                "-O3",
                "-I",
                str(drill),
                "-I",
                str(perf / "data"),
                str(source),
                "-o",
                str(libpath),
            ],
            check=True,
        )
        lib = C.CDLL(str(libpath))
    lib.setup_rules.argtypes = [prepare.INT, prepare.INT, C.c_int]
    lib.setup_rules(*prepare.transitions(drill.parent), 13)
    lib.path_states.argtypes = [C.c_uint64, prepare.UINT, C.c_int, prepare.KEY]
    lib.certify_rows.argtypes = [
        prepare.KEY,
        prepare.UINT,
        prepare.UINT,
        C.c_int,
        prepare.UINT,
    ]
    extract = extractor(drill)

    def load(name):
        file = (
            drill / "dataset"
            if name in ["train", "validation", "test"]
            else perf / "data"
        )
        with np.load(file / (name + ".npz")) as f:
            return {k: f[k] for k in ["board", "y", "d", "routes"]}

    def signature(b):
        return transform_all(np.asarray(b, "u8")).min(0)

    def roots(z):
        b = np.repeat(z["board"], 4)
        g = np.tile(np.arange(4, dtype="u1"), len(z["board"]))
        return b, g, z["d"].ravel()

    panels = {
        s: load(s)
        for s in ["validation", "test", "hard_val", "hard_panel", "confirmation"]
    }
    excluded = set(int(v) for z in panels.values() for v in signature(z["board"]))
    rng = np.random.default_rng(14573)
    pool = {}
    for nm in ["train", "hard_train", "extra_far"]:
        z = load(nm)
        for i in rng.permutation(len(z["board"])):
            # Sample actual training trajectories across the four cost systems.
            for g in rng.choice(4, 2, replace=False):
                d = int(z["d"][i, g])
                route = z["routes"][i, g, :d].copy()
                states = np.empty(d, "u8")
                lib.path_states(int(z["board"][i]), route, d, states)
                for t in {0, int(rng.integers(d)), int(rng.integers(d))}:
                    key = (int(states[t]), int(g))
                    known = pool.setdefault(key, d - t)
                    assert known == d - t
        print(nm, len(pool), flush=True)
    keys = np.array(list(pool), dtype="u8")
    d = np.fromiter(pool.values(), "u1")
    g = keys[:, 1].astype("u1")
    b = keys[:, 0].copy()
    sig = signature(b)
    keep = np.array([int(x) not in excluded for x in sig])
    b, g, d = b[keep], g[keep], d[keep]
    # Cap cost of deep labels; every depth through the rollout region is represented.
    order = rng.permutation(len(b))[:100000]

    def save(name, b, g, d, y=None):
        n = len(b)
        cc = np.empty((n, 6), "u1")
        lib.certify_rows(
            np.ascontiguousarray(b),
            np.ascontiguousarray(g),
            np.ascontiguousarray(d, dtype="u1"),
            n,
            cc,
        )
        yy = cc == d.astype("i2")[:, None] - 1
        assert yy.any(1).all()
        if y is not None:
            assert np.array_equal(y, yy)
        x = extract(b, g)
        np.savez_compressed(out / (name + ".npz"), b=b, g=g, d=d, y=yy, child=cc, x=x)
        print(name, n, flush=True)

    save("train", b[order], g[order], d[order])
    np.savez_compressed(out / "train_keys.npz", b=b[order], g=g[order], d=d[order])
    for name in ["validation", "hard_val", "test", "confirmation", "hard_panel"]:
        z = panels[name]
        b, g, d = roots(z)
        y = z["y"].reshape(-1, 6)
        # Full child-distance certification reserved for training. Test labels already audited.
        np.savez_compressed(out / (name + ".npz"), b=b, g=g, d=d, y=y, x=extract(b, g))
    audit = {
        "seed": 14573,
        "train_examples": len(order),
        "train_boards": len(set(bi for bi, gi in keys[keep][order])),
        "excluded_evaluation_orbits": len(excluded),
        "train_orbit_intersection": len(set(sig[keep][order]) & excluded),
        "depth_counts": {
            str(k): int((np.fromiter(pool.values(), "u1")[keep][order] == k).sum())
            for k in np.unique(np.fromiter(pool.values(), "u1")[keep][order])
        },
    }
    (out / "audit.json").write_text(json.dumps(audit, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--drill", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    generate(a.drill, a.out)
