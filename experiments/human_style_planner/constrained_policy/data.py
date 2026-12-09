"""Build legal two-turn trees and independent exact, per-candidate training targets."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "pattern_witness"))
from bank import open_bank
from engine import TRANS, GOAL_S, build, features, from_moves
from prepare import label

# Absolute order between different first turns is intentional for a shared leaf encoder.
CHILDREN = np.array([[b for b in range(18) if a // 3 != b // 3] for a in range(18)])
IDS = np.arange(6)


def trees(engine, states):
    """Return the 15 four-piece bounds for each first turn and each legal second turn."""
    states = np.asarray(states, dtype=np.int32)
    chunks = []
    for batch in np.array_split(states, (len(states) + 127) // 128):
        child = TRANS[IDS, np.arange(18)[None, :, None], batch[:, None, :]]
        before = features(engine, batch)
        grand = features(engine, child.reshape(-1, 6)).reshape(len(batch), 18, 19, 15)
        grand = grand[:, np.arange(18)[:, None], CHILDREN]
        chunks.append(np.concatenate([before[:, :18, None], grand], axis=2))
    return np.concatenate(chunks)


def teacher(cache):
    """Use five-piece admissible bounds only inside the off-line optimal-distance teacher."""
    import bank
    open_bank(cache)
    source = (ROOT / "pattern_witness/pattern5.cpp").read_bytes() + (HERE / "teacher.cpp").read_bytes()
    stem = "arb-exact-children-" + hashlib.sha256(source).hexdigest()[:12]
    folder = Path(tempfile.gettempdir())
    so = folder / (stem + ".so")
    if not so.exists():
        cpp = folder / f"{stem}-{os.getpid()}.cpp"
        cpp.write_bytes(source)
        temp = folder / f"{stem}-{os.getpid()}.so"
        subprocess.run(["c++", "-O3", "-std=c++17", "-fPIC", "-shared", str(cpp), "-o", str(temp)], check=True)
        os.replace(temp, so)
    lib = C.CDLL(str(so))
    ints = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    byte = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    lib.initialize.argtypes = [ints, ints, C.c_void_p]
    lib.child_targets.argtypes = [ints, byte, C.c_int, byte]
    tag = hashlib.sha256((bank.HERE/"pattern5.cpp").read_bytes()+TRANS.tobytes()+GOAL_S.tobytes()).hexdigest()[:12]
    array = np.load(cache / f"five-{tag}.npy", mmap_mode="r")
    lib.initialize(TRANS, GOAL_S, array.ctypes.data)
    return lib


def split(args):
    engine = build()
    teach = teacher(args.cache)
    args.output.mkdir(exist_ok=True, parents=True)
    def save(name, s, d, y, **info):
        d = np.ascontiguousarray(d, dtype=np.uint8)
        s = np.ascontiguousarray(s, dtype=np.int32)
        q = np.empty((len(s), 18), np.uint8)
        teach.child_targets(s, d, len(s), q)
        np.testing.assert_array_equal(q == d[:, None].astype(int)-1, y.astype(bool))
        np.savez_compressed(args.output/f"{name}.npz", s=s, d=d, q=q, y=y, **info)
        np.save(args.output/f"{name}-x.npy", trees(engine, s))
        print(name, len(s), flush=True)

    if args.fresh:
        rng = np.random.default_rng(2085108)
        forbidden = set()
        for k in ("train", "additional", "validation", "extra", "official"):
            forbidden.update(s.tobytes() for s in np.load(args.cache / f"{k}-labels.npz")["s"])
        forbidden.update(s.tobytes() for s in np.load(ROOT/"pattern_witness/results/uniform_rows.npz")["states"])
        leaf_file = args.output / "leaf-fitted-states.npy"
        extra_held = set()
        if leaf_file.is_file():
            extra_held = {r.tobytes() for r in np.load(leaf_file)}
        s, scrambles = [], []
        while len(s) < 3000:
            seq = []
            for _ in range(24):
                choices = [a for a in range(18) if not seq or a//3 != seq[-1]//3]
                seq.append(int(rng.choice(choices)))
            state = from_moves(seq)
            if state.tobytes() in forbidden or state.astype(np.uint8).tobytes() in extra_held:
                continue
            forbidden.add(state.tobytes()); s.append(state); scrambles.append(seq)
        rec = label(engine, s)
        save("fresh", s, rec["d"], rec["y"], moves=scrambles)
        return
    for k,n in [("validation",4000), ("train",args.n),("extra",6492),("official",240)]:
        d = np.load(args.cache/f"{k}-labels.npz")
        opt = {}
        if k in ("official", "extra"):
            starts = [json.loads(r) for r in (ROOT/"data"/("wca_benchmark.jsonl" if k=="official" else "wca_pretraining.jsonl")).read_text().splitlines()]
            by_state = {}
            for row in starts:
                by_state.setdefault(from_moves(row["scramble_moves"]).tobytes(), row)
            lookup = [by_state[s.tobytes()] for s in d["s"][:n]]
            opt = dict(ids=[r["id"] for r in lookup], groups=[r["competition_id"] for r in lookup])
        save(k,d["s"][:n],d["d"][:n],d["y"][:n],**opt)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n", type=int, default=50000)
    p.add_argument("--fresh", action="store_true")
    split(p.parse_args())
