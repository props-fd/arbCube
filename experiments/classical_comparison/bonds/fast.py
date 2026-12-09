"""Compiled aggregation for both the learned graph and hand-scored graph."""

import ctypes
from pathlib import Path
import subprocess
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent


class FastFrame:
    def __init__(self, g):
        self.g = g
        self.temp = tempfile.TemporaryDirectory(prefix="arbcube-contacts-")
        lib = Path(self.temp.name) / "contacts.so"
        subprocess.run(
            [
                "c++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(HERE / "contact.cpp"),
                "-o",
                str(lib),
            ],
            check=True,
        )
        self.lib = ctypes.CDLL(str(lib))
        self.fn = self.lib.contacts
        C = ctypes.c_int
        P = ctypes.c_void_p
        self.fn.argtypes = [C] * 6 + [P] * 7 + [C, P]
        self.fn.restype = None
        m, n = g.cube.M, len(g.nodes)
        items = [np.stack([g.nodefaces, np.zeros_like(g.nodefaces), g.nodefaces], axis=-1)]
        for (u, v), src in zip(g.links, g.sources):
            items.append(np.stack([u, v, src], axis=-1))
        self.buffers = [
            np.stack((g.local_u, g.local_v), -1),
            g.degree,
            [z.shape[1] for z in items],
            np.concatenate(items, axis=1),
            g.product,
            g.dist,
        ]
        self.buffers = [
            np.ascontiguousarray(x, dtype="int32" if i < 5 else "int8")
            for i, x in enumerate(self.buffers)
        ]
        self.args = [n, m, len(g.dist), g.ident, len(g.local_u)] + [
            x.ctypes.data for x in self.buffers
        ]

    def describe(self, states, hist=True):
        f = np.ascontiguousarray(self.g.frames(states), dtype="int16")
        z = np.zeros((len(states), self.g.cube.M, 225 if hist else 6), dtype="float32")
        self.fn(len(states), *self.args, f.ctypes.data, int(hist), z.ctypes.data)
        return z
