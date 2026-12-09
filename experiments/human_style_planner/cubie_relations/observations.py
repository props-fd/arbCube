"""Build compact three-cubie pattern observations and confirm on new uniform legal states."""

import argparse
import ctypes as C
import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "cross_transfer"))
from engine import TRANS, GOAL_S, build, LOCATION, EDGES, CORNERS
from prepare import label

N_FEATS = 198


def load():
    source = HERE / "triples.cpp"
    tag = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    path = Path(tempfile.gettempdir()) / f"arbcube-triples-{tag}.so"
    if not path.exists():
        temp = path.with_suffix(f".{os.getpid()}.so")
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(source),
                "-o",
                str(temp),
            ],
            check=True,
        )
        os.replace(temp, path)
    lib = C.CDLL(str(path))
    arr = lambda t: np.ctypeslib.ndpointer(dtype=t, flags="C_CONTIGUOUS")
    lib.init.argtypes = [arr(np.int32), arr(np.int32)]
    lib.observe.argtypes = [arr(np.int32), C.c_int, arr(np.uint8)]
    lib.init(TRANS, GOAL_S)
    return lib


def observe(lib, states):
    s = np.ascontiguousarray(states, np.int32)
    out = np.empty((len(s), 18, N_FEATS), np.uint8)
    lib.observe(s, len(s), out)
    return out


def main(a):
    lib = load()
    a.cache.mkdir(exist_ok=True, parents=True)
    held = set()
    for split in ["validation", "extra", "official", "train", "additional"]:
        source = np.load(a.labels / f"{split}-labels.npz")
        for s in source["s"]:
            held.add(s.tobytes())
        out = observe(lib, source["s"])
        np.save(a.cache / f"{split}.npy", out)
        print(split, len(out), flush=True)
    rng = np.random.default_rng(831409)
    edges = np.array([[LOCATION[0][v] for v in g] for g in EDGES])
    corners = np.array([[LOCATION[5][v] for v in g] for g in CORNERS])
    new = []
    while len(new) < a.n:
        b = a.n - len(new) + 3
        slots = rng.random((b, 12)).argsort(1)[:, :5]
        poses = edges[slots, rng.integers(2, size=(b, 5))]
        corner = corners[rng.integers(8, size=b), rng.integers(3, size=b)]
        for st in np.column_stack([poses, corner]).astype(np.int32):
            if st.tobytes() not in held:
                held.add(st.tobytes())
                new.append(st)
                if len(new) == a.n:
                    break
    data = label(build(), new)
    np.save(a.cache / "fresh.npy", observe(lib, np.asarray(new)))
    np.savez_compressed(
        a.cache / "fresh-labels.npz", **{k: data[k] for k in ["s", "d", "y"]}
    )
    print("fresh", len(new), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--n", type=int, default=12000)
    main(p.parse_args())
