"""Binding for the compact cubie graph and matched classical ranking kernels."""

import ctypes as ct
from pathlib import Path
import subprocess
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
P = ct.c_void_p


def bind(lib, name, params, returns=None):
    f = getattr(lib, name)
    f.argtypes = params
    f.restype = returns
    return f


class CubieMessages:
    def __init__(self, cube, pdb):
        self.temp = tempfile.TemporaryDirectory()
        so = Path(self.temp.name) / "cubie_messages.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                str(HERE / "student.cpp"),
                "-o",
                str(so),
            ],
            check=True,
        )
        self.lib = ct.CDLL(str(so))
        create = bind(self.lib, "create_graph", [P, P, P, P, ct.c_int], P)
        self.delete = bind(self.lib, "delete_graph", [P])
        self.score_fn = bind(self.lib, "score_graph", [P, ct.c_int, P, P, P, P, P])
        self.indices_fn = bind(self.lib, "feature_indices", [P, ct.c_int, P, P, P, P])
        self.squared_fn = bind(self.lib, "squared", [ct.c_int, ct.c_int, P, P])
        self.rank_fn = bind(self.lib, "fractional_ranks", [ct.c_int, P, P])
        self.adj = np.full((80, 8), -1, dtype=np.int32)
        for s, at in enumerate(cube.slots):
            ids = np.where(np.abs(cube.slots - at).sum(1) == 2)[0]
            self.adj[s, : len(ids)] = ids
        self.pose_slot = pdb.pose_slot.astype(np.int32)
        self.k = pdb.sizes.astype(np.int32)
        self.pdb = pdb
        self.handle = create(
            self.pose_slot.ctypes.data,
            pdb.dist.ctypes.data,
            self.k.ctypes.data,
            self.adj.ctypes.data,
            pdb.dist.shape[1],
        )
        self.weights_count = 1 + 5 * 8 * 3 * 21

    def __del__(self):
        if hasattr(self, "handle"):
            self.delete(self.handle)

    def indices(self, pose, candidates, dist):
        ids = np.zeros((len(candidates), 27, 5), dtype=np.int16)
        self.indices_fn(
            self.handle,
            len(candidates),
            pose.ctypes.data,
            candidates.ctypes.data,
            dist.ctypes.data,
            ids.ctypes.data,
        )
        return ids

    def graph(self, current, candidates, dist, weights):
        values = np.empty(len(dist), dtype=np.float64)
        self.score_fn(
            self.handle,
            len(dist),
            current.ctypes.data,
            candidates.ctypes.data,
            dist.ctypes.data,
            weights.ctypes.data,
            values.ctypes.data,
        )
        return values

    def squares(self, x):
        v = np.empty(len(x), dtype=np.float64)
        self.squared_fn(len(x), x.shape[1], x.ctypes.data, v.ctypes.data)
        return v

    def rank(self, x):
        v = np.empty(len(x), dtype=np.float64)
        self.rank_fn(len(x), x.ctypes.data, v.ctypes.data)
        return v

    def ordering(self, scheme, weights=None, blend=1):
        def score(pose, candidates, dist, joint):
            if weights is not None and blend == 1:
                return self.graph(pose, candidates, dist, weights)
            individual = self.squares(dist)
            if scheme == "single":
                classical = individual
            elif scheme == "pair":
                classical = self.squares(joint)
            else:
                classical = self.rank(individual) + self.rank(self.squares(joint))
            if weights is None:
                return classical
            learned = self.graph(pose, candidates, dist, weights)
            return (1 - blend) * self.rank(classical) + blend * self.rank(learned)

        return score
