"""Exact five-piece distances for every first turn and each of its 15 legal continuations."""

from pathlib import Path
import ctypes as C
import hashlib
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "cross_transfer"))
from engine import TRANS, GOAL_S


def open_bank(cache):
    cache = Path(cache)
    cache.mkdir(exist_ok=True, parents=True)
    src = HERE / "pattern5.cpp"
    tag = hashlib.sha256(
        src.read_bytes() + TRANS.tobytes() + GOAL_S.tobytes()
    ).hexdigest()[:12]
    so = Path(tempfile.gettempdir()) / f"arbcube-five-{tag}.so"
    if not so.exists():
        tmp = so.with_suffix(f".{os.getpid()}.so")
        subprocess.run(
            ["c++", "-std=c++17", "-O3", "-shared", "-fPIC", str(src), "-o", str(tmp)],
            check=True,
        )
        os.replace(tmp, so)
    lib = C.CDLL(str(so))
    c_i = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
    c_u = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
    lib.initialize.argtypes = [c_i, c_i, C.c_void_p]
    lib.features.argtypes = [c_i, C.c_int, c_u]
    lib.save.argtypes = [c_u]
    path = cache / f"five-{tag}.npy"
    if path.exists():
        arr = np.load(path, mmap_mode="r")
        lib.initialize(TRANS, GOAL_S, arr.ctypes.data)
    else:
        lib.initialize(TRANS, GOAL_S, None)
        arr = np.empty((6, 24**5), np.uint8)
        lib.save(arr)
        tmp = cache / f".{tag}.{os.getpid()}.npy"
        np.save(tmp, arr)
        os.replace(tmp, path)
    return lib


def features(bank, states):
    states = np.ascontiguousarray(states, np.int32)
    out = np.empty((len(states), 18, 16, 6), np.uint8)
    bank.features(states, len(states), out)
    assert out.max() < 20
    return out
