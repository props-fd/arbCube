"""A message-passing policy over corner and edge-midpoint frames of the hypercube."""

from collections import deque
from itertools import permutations, product

import numpy as np
import torch
from torch import nn


def rotations(d):
    basis = np.eye(d, dtype=np.int8)
    return np.array(
        [
            r
            for p in permutations(range(d))
            for s in product((-1, 1), repeat=d)
            if round(np.linalg.det(r := basis[:, p] * np.asarray(s, dtype=np.int8))) == 1
        ]
    )


class FrameGraph:
    def __init__(self, cube):
        d = cube.d
        self.cube = cube
        group = rotations(d)
        index = {r.tobytes(): i for i, r in enumerate(group)}
        self.ident = index[np.eye(d, dtype=np.int8).tobytes()]
        actions = np.array([m["R"] for m in cube.moves], dtype=np.int8)
        self.product = np.array([[index[(r @ q).tobytes()] for q in group] for r in actions])
        generators = np.unique(self.product, axis=0)
        distance = np.full(len(group), -1)
        distance[self.ident] = 0
        todo = deque([self.ident])
        while todo:
            src = todo.popleft()
            for tgt in generators[:, src]:
                if distance[tgt] == -1:
                    distance[tgt] = distance[src] + 1
                    todo.append(tgt)
        assert np.all(distance >= 0)
        self.dist = np.array(
            [[distance[index[(r.T @ q).tobytes()]] for q in group] for r in group], dtype=np.int8
        )
        slots = cube.slots
        node = np.flatnonzero((slots != 0).sum(1) >= d - 1)
        node_index = {int(slot): k for k, slot in enumerate(node)}
        geo = slots[node] // 2
        self.local = np.abs(geo[:, None] - geo[None]).sum(-1) == 1
        hops = self.local.astype(int) @ self.local.astype(int)
        second = (hops > 0) & ~self.local & ~np.eye(len(node), dtype=bool)
        self.faces = [np.flatnonzero(geo[:, m["axis"]] == np.sign(m["layer"])) for m in cube.moves]
        self.faces = np.stack(self.faces)
        invslots = np.argsort(cube.slot_perm, axis=1)[:, node]
        self.back = np.array([[node_index[int(slot)] for slot in row] for row in invslots])
        self.links = []
        for adj in (self.local, second):
            src, dst = [], []
            for m in cube.moves:
                active = geo[:, m["axis"]] == np.sign(m["layer"])
                u, v = np.where(adj & active[:, None] & ~active[None, :])
                src.append(u)
                dst.append(v)
            self.links.append((np.stack(src), np.stack(dst)))
        self.nodes = np.arange(len(node))
        # The d-1 or d oriented stickers uniquely determine a proper signed rotation.
        self.pick = np.full((len(node), d), len(cube.pos))
        self.base = np.power(2 * d, np.arange(d))
        self.decode = np.full((len(node), (2 * d) ** d), -1, dtype=np.int16)
        for u, slot in enumerate(node):
            idx = np.flatnonzero(cube.slot_of == slot)
            self.pick[u, : len(idx)] = idx
            normal = np.eye(d, dtype=np.int8)[cube.axis[idx]] * cube.sign[idx, None]
            originals = normal[None, :, :] @ group
            axes = abs(originals).argmax(-1)
            signs = np.take_along_axis(originals, axes[:, :, None], axis=-1).squeeze(-1) > 0
            keys = (2 * axes + signs) @ self.base[: len(idx)]
            assert len(set(keys)) == len(group)
            self.decode[u, keys] = np.arange(len(group))
        self.degree = self.local.sum(-1)
        self.row = np.arange(cube.M)
        self.nodefaces = self.back[self.row[:, None], self.faces]
        self.sources = [self.back[self.row[:, None], u] for u, _ in self.links]
        self.local_u, self.local_v = np.where(self.local)
        self.offsets = np.arange(cube.M) * 75

    def frames(self, states):
        padded = np.pad(states, ((0, 0), (0, 1)), constant_values=0)
        answer = self.decode[self.nodes, (padded[:, self.pick] @ self.base)]
        if np.any(answer < 0):
            raise ValueError("unreachable frame labeling")
        return answer

    def signatures(self, states):
        """Sum one-hot messages by before/after frame distance and local agreement."""
        frames = self.frames(states)
        # First pass: number of directly neighboring slots in the same pose.
        align = frames[:, self.local_u] == frames[:, self.local_v]
        n = len(self.nodes)
        degree = np.zeros((len(frames), n), dtype=np.int16)
        np.add.at(degree, (slice(None), self.local_u), align)
        ctx = np.where(degree == 0, 0, np.where(2 * degree >= self.degree, 2, 1))

        def hist(before, after, context):
            category = (
                np.minimum(before, 4).astype(np.int32) * 5 + np.minimum(after, 4)
            ) * 3 + context
            rows = (
                category
                + self.offsets[None, :, None]
                + np.arange(len(frames))[:, None, None] * 75 * self.cube.M
            )
            return (
                np.bincount(rows.ravel(), minlength=len(frames) * self.cube.M * 75)
                .reshape(len(frames), self.cube.M, 75)
                .astype("float32")
                / rows.shape[-1]
            )

        src = self.nodefaces
        pre = frames[:, src]
        post = self.product[self.row[:, None], pre]
        features = [hist(self.dist[self.ident, pre], self.dist[self.ident, post], ctx[:, src])]
        for (u, v), src in zip(self.links, self.sources):
            curr = frames[:, u]
            outside = frames[:, v]
            incoming = self.product[self.row[:, None], frames[:, src]]
            features.append(
                hist(
                    self.dist[curr, outside],
                    self.dist[incoming, outside],
                    np.maximum(ctx[:, v], ctx[:, src]),
                )
            )
        return np.concatenate(features, axis=-1)


class MoveGraphNet(nn.Module):
    """Shared learned contact messages, followed by one move-node update."""

    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        f = 75 if kind == "node" else 225
        self.messages = nn.Linear(f, 48)
        self.score = nn.Sequential(nn.SiLU(), nn.Linear(48, 16), nn.SiLU(), nn.Linear(16, 1))
        self.skip = nn.Linear(f, 1, bias=False)

    def forward(self, x):
        if self.kind == "node":
            # Collapse first-pass neighborhood context too: each node sees only its own pose.
            unary = x[..., :75].reshape(*x.shape[:-1], 25, 3).sum(-1)
            x = unary[:, :, :, None].expand(-1, -1, -1, 3).reshape(*x.shape[:-1], 75) / 3
        return (self.score(self.messages(x)) + self.skip(x)).squeeze(-1)


def hand_scores(features):
    """Total per-node and cross-cut pose improvements, used as classical block heuristics."""
    h = features.reshape(*features.shape[:-1], 3, 5, 5, 3).sum(-1)
    before = np.arange(5)[:, None]
    after = np.arange(5)[None, :]
    progress = (h * (before - after)).sum((-1, -2))
    exact = (h * ((after == 0).astype(int) - (before == 0))).sum((-1, -2))
    return {
        "frame": progress[..., 0],
        "bonds": (progress + exact).sum(-1),
        "coherence": exact.sum(-1),
        "local": progress.sum(-1),
    }
