"""Mixed corner/edge pattern distances, with factor identities fixed across boards."""

from pathlib import Path
import ctypes as ct
import os
import weakref
import json
import subprocess
import sys
import tempfile
import hashlib
import numpy as np

HERE = Path(__file__).resolve().parent
CORNER = [(0, 1, 2), (0, 3, 4), (1, 2, 4), (1, 2, 3)]
EDGE = [(5, 6, 7), (5, 8, 9), (6, 8, 10), (7, 9, 10)]


def design(size=3):
    if size in (2, 5):
        cs = [(0, 1), (1, 2), (2, 3), (3, 4)]
        es = [(5, 6), (7, 8), (9, 10), (5, 10)] if size == 2 else EDGE
    else:
        cs, es = CORNER, EDGE
    return [(c, e) for c in cs for e in es]


class Engine:
    def __init__(self, patterns, drill=None):
        path = HERE / "transitions.npz"
        if not path.exists():
            sys.path.insert(0, str(drill))
            import prepare

            trans, start = prepare.transitions(drill.parent)
            np.savez(path, trans=trans, start=start)
        z = np.load(path)
        source = HERE / "patterns.cpp"
        so = Path(tempfile.gettempdir()) / (
            "mixedfactor-"
            + hashlib.sha256(source.read_bytes()).hexdigest()[:16]
            + ".so"
        )
        if not so.is_file():
            tmp = Path(str(so) + "." + str(os.getpid()))
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-O3",
                    "-shared",
                    "-fPIC",
                    str(source),
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            tmp.replace(so)
        self.lib = ct.CDLL(str(so))
        I = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        U = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
        self.lib.new_tables.argtypes = []
        self.lib.new_tables.restype = ct.c_void_p
        self.lib.free_tables.argtypes = [ct.c_void_p]
        self.lib.add.argtypes = [ct.c_void_p, I, ct.c_int, I, ct.c_int, I, I]
        self.lib.add.restype = ct.c_size_t
        self.lib.features.argtypes = [
            ct.c_void_p,
            np.ctypeslib.ndpointer(dtype=np.uint64, flags="C_CONTIGUOUS"),
            U,
            ct.c_int,
            U,
        ]
        self.handle = self.lib.new_tables()
        self.release = weakref.finalize(self, self.lib.free_tables, self.handle)
        self.sizes = []
        for c, e in patterns:
            n = self.lib.add(
                self.handle,
                np.array(c, "i4"),
                len(c),
                np.array(e, "i4"),
                len(e),
                z["trans"],
                z["start"],
            )
            self.sizes.append(n)

    def compute(self, b, g):
        b = np.ascontiguousarray(b, dtype=np.uint64)
        g = np.ascontiguousarray(g, dtype=np.uint8)
        if b.ndim != 1 or g.shape != b.shape or (g > 3).any():
            raise ValueError("Expected one grammar in 0..3 for each packed board.")
        t = np.empty((len(b), 6, 7, len(self.sizes)), "u1")
        self.lib.features(self.handle, b, g, len(b), t)
        return t


def init(drill=None, size=3):
    lib = Engine(design(size), drill)
    return lib, lib.sizes


def features(lib, boards, grammar):
    return lib.compute(boards, grammar)


def prepare_data(drill, folder, size):
    lib, sizes = init(drill, size)
    folder.mkdir(exist_ok=True, parents=True)
    print(
        "Table entries for four rules",
        4 * sum(sizes),
        "range",
        min(sizes),
        max(sizes),
        flush=True,
    )
    for split in ("validation", "train", "test"):
        src = np.load(drill / "dataset" / f"{split}.npz")
        b = np.repeat(src["board"], 4)
        g = np.tile(np.arange(4), len(src["board"]))
        x = src["x"].reshape(-1, 6, 7, 2)
        mixed = features(lib, b, g)
        mixed[x[..., 0] == 255] = 255
        np.savez_compressed(
            folder / f"{split}.npz",
            x=mixed,
            y=src["y"],
            board=src["board"],
            base=x,
            d=src["d"],
        )
        print(split, mixed.shape, flush=True)
    (folder / "schema.json").write_text(
        json.dumps({"size": size, "entries": 4 * sum(sizes), "factors": design(size)})
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("drill", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--size", type=int, default=3)
    a = p.parse_args()
    prepare_data(a.drill, a.folder, a.size)


def init_custom(selection):
    """Allocate only the (size, pattern index) pairs the caller intends to query."""
    return Engine([design(size)[p] for size, p in selection])


def custom_features(lib, count, b, g):
    if count != len(lib.sizes):
        raise ValueError("Unexpected pattern count")
    return lib.compute(b, g)
