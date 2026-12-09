"""Certify optimal first moves for 4D states at distance at most six."""

import ctypes
from pathlib import Path
import subprocess
import tempfile

import numpy as np


class Oracle:
    def __init__(self, cube):
        assert (len(cube.solved), cube.M) in ((54, 12), (216, 48))
        self.moves = cube.M
        self.temp = tempfile.TemporaryDirectory(prefix="arb-oracle-")
        artifact = Path(self.temp.name) / "oracle.so"
        subprocess.run(
            [
                "c++",
                f"-DPUZZLE_STICKERS={len(cube.solved)}",
                f"-DPUZZLE_MOVES={cube.M}",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(artifact),
            ],
            check=True,
        )
        lib = self.lib = ctypes.CDLL(str(artifact))
        vector = np.ctypeslib.ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")
        lib.make_oracle.argtypes = [vector, vector]
        lib.make_oracle.restype = ctypes.c_void_p
        lib.oracle_label.argtypes = [
            ctypes.c_void_p,
            vector,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint64),
        ]
        lib.oracle_size.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.handle = lib.make_oracle(
            cube.gather.astype("uint8", order="C"), cube.solved.astype("uint8", order="C")
        )

    def label(self, state, bound):
        assert 1 <= bound <= 6
        depth, mask = ctypes.c_int(), ctypes.c_uint64()
        self.lib.oracle_label(
            self.handle,
            np.ascontiguousarray(state, np.uint8),
            bound,
            ctypes.byref(depth),
            ctypes.byref(mask),
        )
        return depth.value, np.asarray([bool(mask.value >> k & 1) for k in range(self.moves)])

    def sizes(self):
        return dict(
            unique_permutations=[self.lib.oracle_size(self.handle, d) for d in range(4)],
            goal_color_states=self.lib.oracle_size(self.handle, -1),
        )
