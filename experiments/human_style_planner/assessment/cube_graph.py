"""Load Cube20 scrambles as sticker graphs with complete optimal solutions.

Requires NumPy. Run: python cube20_loader.py path/to/htm4.zip
Move IDs index MOVE_NAMES. A face turn of 90, 180 or 270 degrees costs one.
"""

import argparse
from itertools import product
from zipfile import ZipFile

import numpy as np


FACES = "URFDLB"
NORMALS = np.array([(0, 1, 0), (1, 0, 0), (0, 0, 1),
                    (0, -1, 0), (-1, 0, 0), (0, 0, -1)], dtype=np.int8)
MOVE_NAMES = tuple(face + suffix for face in FACES for suffix in ("", "2", "'"))
INVERSE = np.array([3 * (a // 3) + 2 - (a % 3) for a in range(18)], dtype=np.uint8)


def load_words(path):
    """Return one 20-turn scramble per row as compact integer move IDs."""
    with ZipFile(path) as archive:
        lines = archive.read("htm4.txt").splitlines()
    if not lines or any(len(line) != 40 for line in lines):
        raise ValueError("Expected one 20-turn word per line")
    codes = np.frombuffer(b"".join(lines), dtype=np.uint8).reshape(-1, 20, 2)
    face_id = np.full(256, 255, dtype=np.uint8)
    for i, name in enumerate(FACES):
        face_id[ord(name)] = i
    faces = face_id[codes[:, :, 0]]
    amounts = codes[:, :, 1] - ord("1")
    if faces.max() >= 6 or amounts.max() >= 3:
        raise ValueError("Found an unknown face or turn amount")
    return 3 * faces + amounts


class StickerGraph:
    """The public arrays describe fixed sticker slots in 3D space.

    edge_index has shape (2, E). Edge type 0 joins neighboring stickers
    on a face. Type 1 joins stickers attached to the same physical piece.
    Both directions are included. The observed node color varies by state.
    """

    def __init__(self):
        stickers = [(p, tuple(n)) for n in NORMALS
                    for p in product((-1, 0, 1), repeat=3) if np.dot(p, n) == 1]
        self.position = np.array([p for p, n in stickers], dtype=np.int8)
        self.normal = np.array([n for p, n in stickers], dtype=np.int8)
        self.goal_color = np.repeat(np.arange(6, dtype=np.uint8), 9)
        slot = {key: i for i, key in enumerate(stickers)}
        self._gather = []
        for normal in NORMALS:
            moved = np.flatnonzero(self.position @ normal == 1)
            def clockwise(v):
                return np.cross(v, normal) + np.outer(v @ normal, normal)
            positions = clockwise(self.position[moved])
            normals = clockwise(self.normal[moved])
            destinations = np.arange(54)
            destinations[moved] = [slot[(tuple(p), tuple(n))] for p, n in zip(positions, normals)]
            gather = np.argsort(destinations)
            self._gather.extend((gather, gather[gather], gather[gather[gather]]))
        self._gather = np.array(self._gather)

        delta = np.abs(self.position[:, None] - self.position[None, :]).sum(axis=2)
        same_face = self.goal_color[:, None] == self.goal_color[None, :]
        contact = (delta == 1) & same_face
        same_piece = (delta == 0) & ~same_face
        self.edge_index = np.stack(np.where(contact | same_piece))
        self.edge_type = same_piece[tuple(self.edge_index)].astype(np.uint8)

    def apply(self, colors, actions):
        """Apply an individual move to every row of a batch of states."""
        return np.take_along_axis(colors, self._gather[actions], axis=1)

    def examples(self, words, depth):
        """Return observed colors (B,54) and a full optimal solution (B,depth).

        Each solution's first column is an optimal next-turn label for depth > 0.
        Work in batches, e.g. words[start:start+1024].
        """
        if words.ndim != 2 or words.shape[1] != 20 or not 0 <= depth <= 20:
            raise ValueError("Expected words of length 20 and a depth between 0 and 20")
        colors = np.broadcast_to(self.goal_color, (len(words), 54)).copy()
        for turns in words[:, :depth].T:
            colors = self.apply(colors, turns)
        return colors, INVERSE[words[:, :depth][:, ::-1]]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip")
    args = parser.parse_args()
    words = load_words(args.zip)
    graph = StickerGraph()
    sample = words[np.linspace(0, len(words) - 1, 1000, dtype=int)]
    for depth in (0, 8, 10, 12, 14, 20):
        colors, solutions = graph.examples(sample, depth)
        for turns in solutions.T:
            colors = graph.apply(colors, turns)
        assert np.all(colors == graph.goal_color)
    print(f"{len(words):,} paths, {graph.edge_index.shape[1]} directed edges. Sample replay passed.")
