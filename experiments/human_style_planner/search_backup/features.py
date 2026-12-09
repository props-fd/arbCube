"""Build the identical capped 3-ply move tree and leaf evidence for all competitors."""

from pathlib import Path
import ctypes as C
import os
import sys
import hashlib
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cross_transfer"))
from engine import TRANS, GOAL_S, I
from scipy.ndimage import gaussian_filter


def build():
    source = HERE / "neighborhood.cpp"
    prior = HERE.parent / "cross_transfer/engine.cpp"
    key = hashlib.sha256(source.read_bytes() + prior.read_bytes()).hexdigest()[:16]
    path = Path(tempfile.gettempdir()) / f"arbcube-bellman-{key}.so"
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.so")
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(source),
                "-o",
                str(tmp),
            ],
            check=True,
        )
        os.replace(tmp, path)
    b = C.CDLL(str(path))
    f = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
    b.setup.argtypes = [I, I]
    b.setup(TRANS, GOAL_S)
    b.leaf_bins.argtypes = [I, C.c_int, I]
    b.tree.argtypes = [I, C.c_int, f, C.c_int, f]
    return b


def fit_values(lib, s, d):
    codes = np.zeros(len(s), np.int32)
    lib.leaf_bins(np.ascontiguousarray(s, np.int32), len(s), codes)
    # Estimate the residual from the admissible pattern lower bound; partial pooling handles rare leaves.
    x = np.indices((9, 16, 16))[0]
    count = np.bincount(codes, minlength=x.size).reshape(x.shape)
    sums = np.bincount(codes, weights=d - codes // 256, minlength=x.size).reshape(
        x.shape
    )
    parent = (sums.sum((1, 2)) + 1) / (count.sum((1, 2)) + 1)
    n = gaussian_filter(count.astype(float), (0, 1.0, 1.0))
    total = gaussian_filter(sums, (0, 1.0, 1.0))
    return (
        (x + (total + parent[:, None, None] * 2) / (2 + n)).astype(np.float32).ravel()
    )


def trees(lib, s, values, depth):
    xx = np.zeros((len(s), 18, 15, 18 if depth == 3 else 10), np.float32)
    lib.tree(np.ascontiguousarray(s, np.int32), len(s), values, depth, xx)
    return xx


def prepare(cache):
    from experiment import large
    from engine import build as teacher

    lib = build()
    raw = np.load(cache / "train.npz")
    # Disjoint auxiliary examples calibrate approximate terminal distances without any fitting-label reuse.
    perm = np.random.default_rng(792).permutation(len(raw["d"]))
    cal = perm[:20000]
    train = perm[20000:]
    values = fit_values(lib, raw["s"][cal], raw["d"][cal])
    np.save(cache / "values.npy", values)
    (HERE / "results").mkdir(exist_ok=True)
    np.save(HERE / "results/leaf_values.npy", values)
    source = {q: dict(np.load(cache / f"{q}.npz")) for q in ["validation", "official"]}
    source["train"] = {k: raw[k][train] for k in ["s", "d", "y"]}
    more, rows = large(cache, teacher())
    source["large"] = more
    import json

    (cache / "large_rows.json").write_text(
        json.dumps([{"id": r["id"], "competition": r["competition_id"]} for r in rows])
    )
    for split in ["validation", "official", "large", "train"]:
        st = source[split]
        keep = st["d"] > 0
        np.savez_compressed(
            cache / f"{split}_meta.npz", **{q: st[q][keep] for q in ["s", "y", "d"]}
        )
        s = st["s"][keep]
        x = np.lib.format.open_memmap(
            cache / f"{split}_tree.npy",
            mode="w+",
            dtype=np.float16,
            shape=(len(s), 18, 15, 18),
        )
        for lo in range(0, len(s), 256):
            x[lo : lo + 256] = trees(lib, s[lo : lo + 256], values, 3).astype(
                np.float16
            )
        del x
        print(split, len(s), flush=True)


if __name__ == "__main__":
    import argparse

    sys.path.insert(0, str(HERE.parent / "cross_lookahead"))
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True, type=Path)
    prepare(p.parse_args().cache)
