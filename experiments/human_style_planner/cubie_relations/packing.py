"""Expand per-triple distance changes into five base-three bytes for each first move."""

from pathlib import Path
import numpy as np
import ctypes as C
from observations import load
import argparse


def masks(lib, s):
    st = np.ascontiguousarray(s, np.int32)
    out = np.empty((len(st), 18, 20, 5), np.uint8)
    lib.mask.argtypes = [
        np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS"),
        C.c_int,
        np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS"),
    ]
    lib.mask(st, len(st), out)
    return out


def main(a):
    lib = load()
    for k in ["validation", "extra", "official", "train", "additional", "fresh"]:
        path = a.cache if k == "fresh" else a.labels
        ar = np.load(path / f"{k}-labels.npz")
        np.save(a.cache / f"{k}-mask.npy", masks(lib, ar["s"]))
        print(k, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    main(p.parse_args())
