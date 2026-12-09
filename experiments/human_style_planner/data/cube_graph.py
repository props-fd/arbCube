"""Kociemba URFDLB row-major sticker coordinates. All permutations gather source slots."""

from functools import lru_cache
from itertools import product, permutations
import re
import numpy as np

FACES = "URFDLB"
NORMALS = [(0, 1, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0), (-1, 0, 0), (0, 0, -1)]
SLOTS = []
for i, n in enumerate(NORMALS):
    for r in (-1, 0, 1):
        for c in (-1, 0, 1):
            p = [
                (c, 1, r),
                (1, -r, -c),
                (c, -r, 1),
                (c, -1, -r),
                (-1, -r, c),
                (-c, -r, -1),
            ][i]
            SLOTS.append((p, n))
P = np.array([p for p, n in SLOTS])
N = np.array([n for p, n in SLOTS])
GOAL = np.repeat(np.arange(6, dtype=np.uint8), 9)
ID = np.arange(54, dtype=np.uint8)
D = np.abs(P[:, None] - P[None, :]).sum(2)
same = GOAL[:, None] == GOAL
face = (D == 1) & same
cubie = (D == 0) & ~same
EDGE = np.stack(np.where(face | cubie))
ETYPE = cubie[tuple(EDGE)].astype("uint8")


@lru_cache(None)
def perm(name, power):
    base = {"x": "R", "y": "U", "z": "F", "M": "L", "E": "D", "S": "F"}.get(
        name, name.upper()
    )
    axis = np.array(NORMALS[FACES.index(base)])
    layers = (
        (-1, 0, 1)
        if name in "xyz"
        else (0,)
        if name in "MES"
        else (0, 1)
        if name.islower()
        else (1,)
    )
    src = ID.copy()

    def turn(x):
        return tuple(axis * np.dot(axis, x) - np.cross(axis, x))

    for j, (pos, n) in enumerate(SLOTS):
        if np.dot(pos, axis) in layers:
            src[SLOTS.index((turn(pos), turn(n)))] = j
    p = ID
    for _ in range(power):
        p = p[src]
    return p


ALPH = "URFDLBxyz"
LABELS = [f + s for f in ALPH for s in ("", "2", "'")]
PERMS = np.array([perm(f, k) for f in ALPH for k in (1, 2, 3)])
TOKEN = re.compile(r"([URFDLB]w|[URFDLBurfdlbMESxyzXYZ])((?:2'?|'2|3|')?)")


def lex(text):
    text = "".join(
        c
        for c in text.replace("’", "'").replace("′", "'")
        if c not in "↑↓→←.," and not c.isspace()
    )
    while "(" in text:
        new = re.sub(r"\(([^()]*)\)([2-9]?)", lambda m: m[1] * int(m[2] or 1), text)
        if new == text:
            raise ValueError("grouping")
        text = new
    ts = TOKEN.findall(text)
    if "".join(s + a for s, a in ts) != text:
        raise ValueError("notation")
    return [
        (
            s[0].lower() if s.endswith("w") or s in "XYZ" else s,
            3 if a in ("'", "3") else 2 if "2" in a else 1,
        )
        for s, a in ts
    ]


# Emit one fixed-classifier action per turn. Wide/slice turns use exactly equivalent face turns plus view rotation.
@lru_cache(None)
def expand(name, power):
    if name in ALPH:
        return [3 * ALPH.index(name) + power - 1]
    target = perm(name, power)
    sides = {"M": (1, 4), "E": (0, 3), "S": (2, 5)}.get(name)
    ax = "xyz"[
        {"r": 0, "l": 0, "u": 1, "d": 1, "f": 2, "b": 2, "M": 0, "E": 1, "S": 2}[name]
    ]
    if sides is None:
        sides = ((FACES.index(name.upper()) + 3) % 6,)
    for rot_k in (1, 2, 3):
        rot = 3 * ALPH.index(ax) + rot_k - 1
        for amounts in product((1, 2, 3), repeat=len(sides)):
            turns = [3 * f + k - 1 for f, k in zip(sides, amounts)] + [rot]
            p = ID
            for t in turns:
                p = p[PERMS[t]]
            if np.array_equal(p, target):
                return turns
    raise ValueError((name, power))


def actions(tokens):
    return [v for t in tokens for v in expand(*t)]


def apply(state, actions):
    for a in actions:
        state = state[PERMS[a]]
    return state


def solved(s):
    return bool(np.all(s.reshape(6, 9) == s[4::9, None]))


SYMS = []
for perm_ in permutations(range(3)):
    for signs in product((-1, 1), repeat=3):
        rot = np.eye(3, dtype=int)[list(perm_)] * np.array(signs)[:, None]
        if round(np.linalg.det(rot)) != 1:
            continue
        dest = np.array(
            [SLOTS.index((tuple(rot @ p), tuple(rot @ n))) for p, n in SLOTS]
        )
        SYMS.append((np.argsort(dest), GOAL[dest[::9]]))
INV = np.stack([i for i, c in SYMS])
COLOR = np.stack([c for i, c in SYMS])


def statekey(state):
    return min(row.tobytes() for row in np.take_along_axis(COLOR, state[INV], axis=1))
