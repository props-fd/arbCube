"""Exact independent, oriented-cubie pattern databases under the puzzle's legal moves."""

from itertools import permutations
import numpy as np


class CubieType:
    def __init__(self, cube, slots, sticker_ids):
        self.slots = slots
        self.positions = np.array([sticker_ids[slot] for slot in slots])
        self.home_colors = cube.solved[self.positions]
        self.color_to_home = {
            int(np.left_shift(1, colors).sum()): row
            for row, colors in enumerate(self.home_colors)
        }
        ordered = np.array([p for ids in self.positions for p in permutations(ids)])
        self.powers = len(cube.pos) ** np.arange(ordered.shape[1], dtype=np.int64)
        self.keys = np.sort(ordered @ self.powers)
        n = len(self.keys)
        self.order = np.searchsorted(self.keys, ordered @ self.powers)
        self.transition = np.empty((n, cube.M), dtype=np.int16)
        for m, perm in enumerate(cube.perm):
            self.transition[self.order, m] = self.index(perm[ordered])
        goals = self.index(self.positions)
        self.dist = np.full((len(slots), n), 255, dtype=np.uint8)
        for i, goal in enumerate(goals):
            distances = self.dist[i]
            distances[goal] = 0
            frontier = np.array([goal])
            d = 0
            while len(frontier):
                destinations = np.unique(self.transition[frontier])
                frontier = destinations[distances[destinations] == 255]
                d += 1
                distances[frontier] = d
        self.rows = np.arange(len(slots))

    def index(self, ids):
        codes = ids @ self.powers
        config = np.searchsorted(self.keys, codes)
        if not np.array_equal(self.keys[config], codes):
            raise ValueError(
                "oriented sticker tuple is not a valid cubie configuration"
            )
        return config

    def encode(self, states):
        """Recover each labeled cubie's oriented configuration from sticker colors."""
        result = np.empty((len(states), len(self.slots)), dtype=np.int16)
        for b, state in enumerate(states):
            colors = state[self.positions].astype(np.int64)
            bitmask = np.left_shift(1, colors).sum(-1)
            home = np.array([self.color_to_home[int(code)] for code in bitmask])
            destinations = np.argsort(home)
            current_positions = self.positions[destinations]
            current_colors = colors[destinations]
            # For each home sticker, locate the same color on its current piece.
            match = self.home_colors[:, :, None] == current_colors[:, None, :]
            if not (match.sum(-1) == 1).all():
                raise ValueError("invalid colored cubie")
            oriented = np.take_along_axis(current_positions, match.argmax(-1), axis=1)
            result[b] = self.index(oriented)
        return result


class CubieTables:
    def __init__(self, cube):
        sticker_ids = [
            np.flatnonzero(cube.slot_of == s) for s in range(len(cube.slots))
        ]
        sizes = np.array([len(ids) for ids in sticker_ids])
        self.types = [
            CubieType(cube, np.flatnonzero(sizes == k), sticker_ids)
            for k in np.unique(sizes)
        ]
        self.n_pieces = len(sizes)

    def encode(self, states):
        return [t.encode(states) for t in self.types]

    def distances(self, successors):
        """Per-type lists, each array indexed by batch, home cubie, candidate move."""
        return [
            t.dist[t.rows[None, :, None], pos] for t, pos in zip(self.types, successors)
        ]

    def successors(self, configs):
        following = [t.transition[q] for t, q in zip(self.types, configs)]
        metrics = {"sum": 0, "square": 0, "max": 0}
        for dist in self.distances(following):
            x = dist.astype(np.int32)
            metrics["sum"] += x.sum(1)
            metrics["square"] += (x * x).sum(1)
            metrics["max"] = np.maximum(metrics["max"], x.max(1))
        return following, metrics
