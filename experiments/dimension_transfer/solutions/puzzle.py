"""Fixed-frame simulator loading and signed-axis move notation, for side length three."""

import hashlib
import sys
from pathlib import Path

import numpy as np

ARCHIVE_SHA = "5bb89a55cfcc1133c61c997a8b1f2d197657c38f4cc08b3b7414174706f683bf"
HERE = Path(__file__).resolve().parent
DEFAULT_ARCHIVE = HERE.parents[2] / "cubetransfer.zip"


def load_engine(archive):
    archive = Path(archive).resolve()
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("unexpected simulator archive")
    sys.path.insert(0, str(archive / "cubetransfer"))
    from cube import Cube, PUZZLES

    PUZZLES["33333"] = (3, 5)
    return Cube


def symbol(axis, sign):
    letter = "ABCDE"[axis]
    return letter if sign > 0 else letter.lower()


def encode_move(move):
    i, j, turn = move["plane"]
    return symbol(move["axis"], move["layer"]) + symbol(i, 1) + symbol(j, turn)


def decode_move(token, cube):
    """Normalize the four ways to write a directed quarter-turn in its plane."""
    if len(token) != 3:
        raise ValueError(token)
    axis, i, j = ["abcde".index(c.lower()) for c in token]
    layer, si, sj = [1 if c.isupper() else -1 for c in token]
    for index, move in enumerate(cube.moves):
        if (
            move["axis"] == axis
            and np.sign(move["layer"]) == layer
            and move["R"][j, i] == si * sj
            and i != j
        ):
            return index
    raise ValueError(f"invalid move {token}")


def color_string(state):
    return "".join(symbol(int(k) // 2, 1 if k % 2 else -1) for k in state)


def replay(cube, state, path):
    """Use forward destination permutations; search uses inverse gather permutations."""
    s = state.copy()
    for action in path:
        s[cube.perm[action]] = s.copy()
    return s


def witnesses(cube, state):
    off = state != cube.solved
    return [int(np.sum(off & (state // 2 == axis))) for axis in range(cube.d)]


def sample(cube, depth, count, seed):
    rng = np.random.default_rng([seed, cube.d, depth])
    unique = set()
    while len(unique) < count:
        states, words = cube.walks(24, depth, rng)
        for seq, history in zip(words, states):
            s = history[-1]
            key = s.tobytes()
            if key in unique or not all(witnesses(cube, s)):
                continue
            unique.add(key)
            yield s, list(map(int, seq))
            if len(unique) == count:
                break
