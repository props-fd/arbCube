"""Kociemba-order sticker geometry and independently checked CFOP stage predicates."""

from pathlib import Path
import json
import numpy as np

FACES = "URFDLB"
NAMES = [f + s for f in FACES for s in ("", "2", "'")]
NORMALS = np.array(
    [(0, 1, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0), (-1, 0, 0), (0, 0, -1)]
)
GOAL = np.repeat(np.arange(6, dtype=np.uint8), 9)
TILES = []
for f, n in enumerate(NORMALS):
    for r in (-1, 0, 1):
        for c in (-1, 0, 1):
            xyz = [
                (c, 1, r),
                (1, -r, -c),
                (c, -r, 1),
                (c, -1, -r),
                (-1, -r, c),
                (-c, -r, -1),
            ][f]
            TILES.append((xyz, tuple(n)))


def rotation(n, whole=False):
    p = np.arange(54)
    for i, (xyz, d) in enumerate(TILES):
        if whole or np.dot(xyz, n) == 1:
            twist = lambda v: tuple(np.dot(v, n) * n + np.cross(v, n))
            p[TILES.index((twist(xyz), twist(d)))] = i
    return p


MOVES = []
for n in NORMALS:
    p = rotation(n)
    MOVES.extend([p, p[p], p[p[p]]])
MOVES = np.array(MOVES)
FRAMES = [np.arange(54)]
for f in FRAMES:
    for n in NORMALS[:3]:
        q = f[rotation(n, True)]
        if not any(np.array_equal(old, q) for old in FRAMES):
            FRAMES.append(q)
ALIGN = {}
for q in FRAMES:
    orig = GOAL[q][4::9]
    ALIGN.setdefault(FACES[orig[3]], (q, np.argsort(orig).astype(np.uint8)))


def apply(state, moves):
    for m in moves:
        state = state[MOVES[m]]
    return state


def parse(text):
    return tuple(NAMES.index(token.replace("2'", "2")) for token in text.split())


def display(ids):
    return " ".join(NAMES[m] for m in ids)


def facelet(tokens):
    return [FACES.index(t[0]) * 9 + int(t[1:]) - 1 for t in tokens.split()]


CORNERS = np.array(
    [
        facelet(s)
        for s in [
            "U9 R1 F3",
            "U7 F1 L3",
            "U1 L1 B3",
            "U3 B1 R3",
            "D3 F9 R7",
            "D1 L9 F7",
            "D7 B9 L7",
            "D9 R9 B7",
        ]
    ]
)
EDGES = np.array(
    [
        facelet(s)
        for s in [
            "U6 R2",
            "U8 F2",
            "U4 L2",
            "U2 B2",
            "D6 R8",
            "D2 F8",
            "D4 L8",
            "D8 B8",
            "F6 R4",
            "F4 L6",
            "B6 L4",
            "B4 R6",
        ]
    ]
)
CASES = json.loads((Path(__file__).parent / "standard_cases.json").read_text())
OLLS = {}
PLLS = {}


def digits(x):
    return tuple((x >> (4 * i)) & 15 for i in range(4))


def shifts(seq, i):
    return tuple(seq[i:]) + tuple(seq[:i])


for eo, co, label in CASES["oll"]:
    for i in range(4):
        OLLS[(shifts(digits(eo), i), shifts(digits(co), i))] = label
for ep, cp, label in CASES["pll"] + [[0x3210, 0x3210, "AUF"]]:
    for i in range(4):
        for j in range(4):
            key = tuple(
                tuple((k + j) % 4 for k in shifts(digits(p), i)) for p in (ep, cp)
            )
            assert key not in PLLS or PLLS[key] == label
            PLLS[key] = label
EDGESET = [frozenset(x) for x in GOAL[EDGES[:4]]]
CORNERSET = [frozenset(x) for x in GOAL[CORNERS[:4]]]
PAIRNAMES = ["FR", "FL", "BL", "BR"]


def align(state, cross):
    q, colors = ALIGN[cross]
    return colors[state[q]]


def facts(state, cross):
    s = align(state, cross)
    e = (s[EDGES] == GOAL[EDGES]).all(1)
    c = (s[CORNERS] == GOAL[CORNERS]).all(1)
    pairs = tuple(bool(a and b) for a, b in zip(e[8:], c[4:]))
    return (
        bool(e[4:8].all()),
        pairs,
        bool((s[:9] == 0).all()),
        bool(np.array_equal(s, GOAL)),
    )


def pairname(index, cross):
    _, colors = ALIGN[cross]
    inverse = np.argsort(colors)
    return "".join(FACES[inverse[FACES.index(f)]] for f in PAIRNAMES[index])


def ollcase(state, cross):
    s = align(state, cross)
    e = tuple(np.argmax(s[EDGES[:4]] == 0, axis=1))
    c = tuple(np.argmax(s[CORNERS[:4]] == 0, axis=1))
    name = OLLS[(e, c)]
    return "OLL skip" if name == "PLL" else "OLL " + name.split("-")[-1]


def pllcase(state, cross):
    s = align(state, cross)
    e = tuple(EDGESET.index(frozenset(x)) for x in s[EDGES[:4]])
    c = tuple(CORNERSET.index(frozenset(x)) for x in s[CORNERS[:4]])
    name = PLLS[(e, c)]
    return "Final layer alignment" if name == "AUF" else name + "-perm"


# Pick a shortest physical reorientation that puts the cross on the bottom.
HOLDS = {}
for letter, normal in zip("xyz", [NORMALS[1], NORMALS[0], NORMALS[2]]):
    m = rotation(normal, True)
    for suffix, q in [("", m), ("2", m[m]), ("'", m[m[m]])]:
        c = GOAL[q][4::9]
        face = FACES[c[3]]
        if face != "D" and face not in HOLDS:
            HOLDS[face] = letter + suffix
            ALIGN[face] = (q, np.argsort(c).astype(np.uint8))
HOLDS["D"] = ""
ALIGN["D"] = (np.arange(54), np.arange(6, dtype=np.uint8))


def relative(moves, cross):
    _, colors = ALIGN[cross]
    return tuple(3 * int(colors[m // 3]) + m % 3 for m in moves)
