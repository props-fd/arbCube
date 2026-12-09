"""Label extended-cross states exactly and expose the same pattern features for all methods."""

from pathlib import Path
import ctypes as C
import hashlib
import os
import subprocess
import sys
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "solver"))
from cube import EDGES, CORNERS, MOVES, GOAL

TYPES = [EDGES] * 5 + [CORNERS]
POSITIONS = [sorted(int(j) for j in group.ravel()) for group in TYPES]
SLOTS = [4, 5, 6, 7, 8, 4]
LOCATION = [{v: j for j, v in enumerate(items)} for items in POSITIONS]
GOAL_S = np.array(
    [LOCATION[i][p[slot, 0]] for i, (p, slot) in enumerate(zip(TYPES, SLOTS))], np.int32
)
TRANS = np.array(
    [
        [[LOCATION[i][j] for j in p[POSITIONS[i]]] for p in np.argsort(MOVES)]
        for i in range(6)
    ],
    np.int32,
)
I = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
U = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")


def build():
    source = HERE / "engine.cpp"
    tag = hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    path = Path(tempfile.gettempdir()) / ("arbcube-xcross-" + tag + ".so")
    if not path.exists():
        target = path.with_suffix(f".{os.getpid()}.so")
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(source),
                "-o",
                str(target),
            ],
            check=True,
        )
        os.replace(target, path)
    lib = C.CDLL(str(path))
    lib.setup.argtypes = [I, I]
    lib.features.argtypes = [I, C.c_int, U]
    lib.labels.argtypes = [I, U, C.POINTER(C.c_uint64)]
    lib.setup(TRANS, GOAL_S)
    return lib


def features(lib, states):
    states = np.ascontiguousarray(states, np.int32)
    f = np.empty((len(states), 19, 15), np.uint8)
    lib.features(states, len(states), f)
    return f


def from_moves(seq):
    s = GOAL_S.copy()
    for m in seq:
        s = TRANS[np.arange(6), m, s]
    return s


def replay_stickers(seq):
    from cube import apply

    s = apply(GOAL, seq)
    return all(
        np.array_equal(s[g[slot]], GOAL[g[slot]]) for g, slot in zip(TYPES, SLOTS)
    )
