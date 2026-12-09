"""Colored stickers on a fixed-coordinate, side-n, d-dimensional Rubik puzzle.

All single layers turn, including inner and middle ones. A move token such as
A-2/BC+ fixes coordinate A at -2 and rotates B toward C by a quarter turn.
Cubie coordinates run from 1-n to n-1 in increments of 2. No free relabeling
of colors or rotations is applied at the goal.
"""

import ctypes
from functools import lru_cache
import hashlib
from itertools import combinations, product
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

N_FEATURES = 59
HERE = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def _kernel():
    source = HERE / "messages.cpp"
    digest = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    build = Path(tempfile.gettempdir()) / ("arbcube-messages-" + str(os.getuid()))
    build.mkdir(exist_ok=True, mode=0o700)
    target = build / ("messages-" + digest + (".dylib" if sys.platform == "darwin" else ".so"))
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=build) as stage:
            tmp = Path(stage) / target.name
            flag = "-dynamiclib" if sys.platform == "darwin" else "-shared"
            subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17",
                            "-fPIC", flag, str(source), "-o", str(tmp)], check=True)
            os.replace(tmp, target)
    library = ctypes.CDLL(str(target))
    fn = library.messages
    fn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 9
    fn.restype = None
    return fn


def _pointers(*a):
    return [x.ctypes.data_as(ctypes.c_void_p) for x in a]


class Cube:
    """A turn fixes its selected layer coordinate and rotates one perpendicular plane."""

    def __init__(self, size, dimension):
        self.n, self.d = n, d = int(size), int(dimension)
        if n not in (2, 3, 4, 5) or d not in (3, 4):
            raise ValueError("implemented sizes 2..5 in three or four dimensions")
        levels = range(1 - n, n, 2)
        stickers = []
        for p in product(levels, repeat=d):
            for a, x in enumerate(p):
                if abs(x) != n - 1:
                    continue
                s = 1 if x > 0 else -1
                normal = list(p)
                normal[a] = s * n
                stickers.append((tuple(normal), p, a, s))
        stickers.sort()
        self.pos = self.positions = np.array([r[0] for r in stickers], dtype=np.int16)
        self.cubies = np.array([r[1] for r in stickers], dtype=np.int16)
        self.axis = np.array([r[2] for r in stickers])
        self.sign = np.array([r[3] for r in stickers])
        self.solved = np.array(2 * self.axis + (self.sign > 0), dtype=np.uint8)
        self.slots, self.slot_of = np.unique(self.cubies, axis=0, return_inverse=True)
        where = {tuple(p): i for i, p in enumerate(self.pos.tolist())}
        neighbor = []
        for ix, p in enumerate(self.pos):
            row = []
            for a in range(d):
                if a != self.axis[ix]:
                    for sign in (-1, 1):
                        q = p.tolist()
                        q[a] += 2 * sign
                        if tuple(q) in where:
                            row.append(where[tuple(q)])
            neighbor.append(row)
        self._degree = np.array(list(map(len, neighbor)), dtype=np.int16)
        self._nbr = np.full((len(stickers), 2 * (d - 1)), -1, dtype=np.int16)
        for i, row in enumerate(neighbor):
            self._nbr[i, :len(row)] = row
        self.edges = np.array([(i, j) for i, row in enumerate(neighbor) for j in row],
                              dtype=np.int16).T.copy()
        self.moves, self.tokens = [], []
        perms, active, crossing = [], [], []
        for a in range(d):
            for layer in levels:
                mask = self.cubies[:, a] == layer
                moved = np.flatnonzero(mask)
                u, v = self.edges[:, (~mask[self.edges[0]]) & mask[self.edges[1]]]
                for i, j in combinations([k for k in range(d) if k != a], 2):
                    for sign in (1, -1):
                        rotation = np.eye(d, dtype=np.int16)
                        rotation[i, i] = rotation[j, j] = 0
                        rotation[j, i], rotation[i, j] = sign, -sign
                        dest = np.arange(len(stickers), dtype=np.int16)
                        dest[moved] = [where[tuple(p)] for p in
                                       (self.pos[moved] @ rotation.T).tolist()]
                        perms.append(dest)
                        self.moves.append(dict(axis=a, layer=layer, plane=(i, j, sign), R=rotation))
                        self.tokens.append(f"{'ABCD'[a]}{layer:+d}/{'ABCD'[i]}{'ABCD'[j]}{'+' if sign == 1 else '-'}")
                        active.append(moved)
                        crossing.append(np.array([u, v]))
        self.M = len(self.moves)
        self.inv = np.arange(self.M, dtype=np.int16) ^ 1
        self.perm = np.stack(perms)
        self.gather = np.array(np.argsort(self.perm, axis=1), dtype=np.int16)
        self._active = active
        self._cross = crossing
        self._active_offsets = np.array([0, *np.cumsum([len(r) for r in active])], dtype=np.int32)
        self._edge_offsets = np.array([0, *np.cumsum([r.shape[1] for r in crossing])], dtype=np.int32)
        self._active_pairs = np.concatenate([np.vstack([row, g[row]]).T
                                             for row, g in zip(active, self.gather)]).astype(np.int16)
        self._cross_triples = np.concatenate([np.stack((u, v, g[v]), axis=1) for (u, v), g in
                                               zip(crossing, self.gather)]).astype(np.int16)
        self._active_pairs = np.ascontiguousarray(self._active_pairs)
        self._cross_triples = np.ascontiguousarray(self._cross_triples)

    def active(self, action):
        return self._active[action]

    def cross_edges(self, action):
        return self._cross[action]

    def step(self, state, action):
        return np.asarray(state)[..., self.gather[action]]

    def replay(self, state, actions):
        """Independent forward scatter using destination rather than inverse gather."""
        current = np.array(state, dtype=np.uint8, copy=True)
        for action in actions:
            next_state = np.empty_like(current)
            next_state[self.perm[action]] = current
            current = next_state
        return current

    def features(self, states):
        """Compute pooled graph messages with one 59-vector per action.

        The leading 50 entries form the joint frequency table (2 x 5 x 5)
        of stationary-anchor neighborhood agreement and the before/after
        pair category along an in-facet edge crossing the slice boundary.
        The trailing 9 form a 3 x 3 table of moved-sticker before/after
        statuses (home, opposite facet, or another axis). The two tables
        are divided by their own number of contributing observations.
        """
        states = np.asarray(states, dtype=np.uint8)
        single = states.ndim == 1
        states = np.ascontiguousarray(states[None] if single else states)
        if states.ndim != 2 or states.shape[1:] != self.solved.shape:
            raise ValueError("expected (stickers,) or (batch, stickers)")
        out = np.empty((len(states), self.M, N_FEATURES), dtype=np.float32)
        _kernel()(len(states), len(self.solved), self.M, self._nbr.shape[1],
                  *_pointers(states, self.solved, self._degree, self._nbr, self._edge_offsets,
                             self._cross_triples, self._active_offsets, self._active_pairs,
                             out))
        return out[0] if single else out

    def cfop(self, token):
        """Standard outer face notation with x=R, y=U, z=F in three dimensions."""
        if self.d != 3 or len(token) not in (1, 2):
            raise ValueError(f"invalid 3D face turn {token}")
        face = token[0]
        axis = "RLUDFB".index(face) // 2
        side = 1 if face in "RUF" else -1
        # Clockwise as seen from outside. Ordered xz has negative normal y.
        turn = (-1 if axis != 1 else 1) * side
        suffix = token[1:]
        if suffix not in ("", "'", "2"):
            raise ValueError(token)
        if suffix == "'":
            turn = -turn
        index = next(i for i, m in enumerate(self.moves) if
                     m["axis"] == axis and m["layer"] == side * (self.n - 1)
                     and m["plane"][2] == turn)
        return (index,) * (2 if suffix == "2" else 1)

    def cfop_colors(self, raw):
        if (self.n, self.d) != (3, 3):
            raise ValueError("raw demonstration facelets refer to the native 3x3x3 cube")
        from .cfop_layout import COLORS, RAW_INDEX
        fields = raw.split() if isinstance(raw, str) else raw
        if len(fields) != 54:
            raise ValueError("54 raw color names required")
        return np.array([COLORS[fields[i]] for i in RAW_INDEX], dtype=np.uint8)
