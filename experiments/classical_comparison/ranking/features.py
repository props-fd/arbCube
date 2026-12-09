"""Exact oriented cubie distances and classical cost summaries for a two-ply action graph."""

from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "pdb"))
from cubie_table import CubieTables


class Featurizer:
    def __init__(self, cube):
        self.cube = cube
        self.tables = CubieTables(cube)
        self.desc = ["max", "sum", "square", "unsolved", "wrong_stickers"]
        for k, g in enumerate(self.tables.types, 1):
            self.desc.extend(
                [f"{metric}_{k}" for metric in ("sum", "square", "unsolved", "wrong", "max")]
            )
        self.wrong = []
        for g in self.tables.types:
            # Piece orientation is explicit. Compare each carried color to the facet it occupies.
            sticker_ids = (g.keys[:, None] // g.powers[None]) % len(cube.solved)
            colors = cube.solved[sticker_ids]
            self.wrong.append(
                (g.home_colors[:, None, :] != colors[None, :, :]).sum(-1).astype("uint8")
            )

    def summary(self, configs):
        traits = []
        for g, pos, wrong in zip(self.tables.types, configs, self.wrong):
            dist = g.dist[g.rows[None, :, None], pos].astype(np.int16)
            # largest single cubie distance lower-bounds the puzzle's distance
            traits.append(
                np.stack(
                    (
                        dist.sum(1),
                        (dist**2).sum(1),
                        (dist > 0).sum(1),
                        wrong[g.rows[None, :, None], pos].sum(1),
                        dist.max(1),
                    ),
                    axis=-1,
                )
            )
        part = np.stack(traits, axis=-2)
        combined = np.concatenate(
            (part[..., -1].max(-1, keepdims=True), part[..., :4].sum(-2)), axis=-1
        )
        return np.concatenate((combined, part.reshape(*part.shape[:-2], -1)), axis=-1).astype(
            np.int16
        )

    def __call__(self, states):
        cfg = self.tables.encode(states)
        current = self.summary([q[:, :, None] for q in cfg])[:, 0]
        first = [t.transition[q] for t, q in zip(self.tables.types, cfg)]
        children = self.summary(first)
        next_batch = [q.transpose(0, 2, 1).reshape(-1, q.shape[1]) for q in first]
        leaves = self.summary(
            [t.transition[q] for t, q in zip(self.tables.types, next_batch)]
        ).reshape(len(states), self.cube.M, self.cube.M, -1)
        return current, children, leaves
