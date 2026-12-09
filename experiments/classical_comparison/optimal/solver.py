"""Optimal search on full 4D sticker puzzles with an oriented-piece pattern database."""

from itertools import permutations
import sys
import time

import numpy as np


class OrientedPieces:
    """Track each piece's location and orientation, preserving sticker identities."""

    def __init__(self, cube):
        self.cube = cube
        slots = [np.flatnonzero(cube.slot_of == i) for i in range(len(cube.slots))]
        self.colors = [cube.solved[ids] for ids in slots]
        self.stickers = slots
        self.sizes = np.array(list(map(len, slots)))
        poses = [p for ids in slots for p in permutations(ids.tolist())]
        self.id_for_pose = {p: i for i, p in enumerate(poses)}
        self.idle = np.array([self.id_for_pose[tuple(s)] for s in slots])
        self.move = np.array(
            [
                [self.id_for_pose[tuple(cube.perm[a, list(p)])] for p in poses]
                for a in range(cube.M)
            ],
            dtype=np.int16,
        )
        pose_slot = {frozenset(ids): i for i, ids in enumerate(slots)}
        self.pose_slot = np.array([pose_slot[frozenset(p)] for p in poses])
        self.edge_pieces = np.where(self.sizes == 2)[0]
        self.dist = np.full((len(slots), len(poses)), 127, dtype=np.int16)
        for row, home in zip(self.dist, self.idle):
            row[home] = 0
            wave = np.array([home])
            while wave.size:
                d = int(row[wave[0]]) + 1
                wave = np.unique(self.move[:, wave])
                wave = wave[row[wave] == 127]
                row[wave] = d
        self.piece_ids = np.arange(len(slots))
        self.color_sets = {tuple(sorted(s)): i for i, s in enumerate(self.colors)}
        self.type_groups = []
        for k in sorted(set(self.sizes)):
            selected = self.sizes == k
            count = max(
                np.sum(selected & (cube.slots[:, m["axis"]] == m["layer"]))
                for m in cube.moves
            )
            self.type_groups.append((selected, int(count)))

    def encode(self, state):
        result = np.empty(len(self.stickers), dtype=np.int16)
        for ids in self.stickers:
            colors = state[ids]
            owner = self.color_sets[tuple(sorted(colors))]
            places = {c: i for c, i in zip(colors, ids)}
            result[owner] = self.id_for_pose[
                tuple(places[c] for c in self.colors[owner])
            ]
        assert (self.dist[self.piece_ids, result] < 127).all()
        return result

    def h(self, distances):
        bound = distances.max(-1)
        for group, delta in self.type_groups:
            bound = np.maximum(
                bound, (distances[..., group].sum(-1) + delta - 1) // delta
            )
        return bound


def backward_table(cube, radius):
    result = {cube.solved.astype(np.uint8).tobytes(): ()}
    wave = [cube.solved.astype(np.uint8)]
    for _ in range(radius):
        following = []
        for state in wave:
            suffix = result[state.tobytes()]
            for a, pred in enumerate(state[cube.gather]):
                k = pred.tobytes()
                if k not in result:
                    result[k] = (int(cube.inv[a]),) + suffix
                    following.append(pred)
        wave = following
    return result


def order_scores(metric, distances, correct):
    if metric == "sum":
        return distances.sum(-1)
    if metric == "square":
        return np.square(distances).sum(-1)
    if metric == "sum_stickers":
        return distances.sum(-1) - correct * 0.25
    raise ValueError(metric)


def ranks(x):
    """Smaller is better, equal values receive midpoint rank."""
    _, which, freq = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(freq) - (freq + 1) / 2)[which]


class Guide:
    def __init__(self, root, cube):
        import io
        import zipfile
        import torch
        from gnn import Graph, GNN

        sys.path.insert(0, str(root / "experiments/graph_transfer/encoder"))
        from transfer import FeatureMap, Policy

        with zipfile.ZipFile(root / "cubetransfer.zip") as z:
            weights = z.read("cubetransfer/out_slot/gnn_333.pt")
        net = GNN().eval()
        net.add_puzzle("333")
        net.load_state_dict(
            torch.load(io.BytesIO(weights), weights_only=True, map_location="cpu")
        )
        w = np.load(
            root / "experiments/graph_transfer/encoder/results/readouts_4d.npz"
        )["281_source"]
        self.policy = Policy(
            FeatureMap(Graph(cube, "cpu"), "source", net, 21282), torch.from_numpy(w)
        )
        self.policy.logits(cube.solved.astype(np.uint8)[None])

    def __call__(self, state):
        return self.policy.logits(state[None])[0].numpy()


def solve(
    cube,
    pdb,
    perimeter,
    guide,
    state,
    config,
    cap,
    radius=2,
    parity=False,
    pair=None,
    scorer=None,
):
    start = time.perf_counter()
    pose = pdb.encode(state)
    metric, weight, scope = config
    lower = int(pdb.h(pdb.dist[pdb.piece_ids, pose]))
    if pair is not None:
        lower = max(lower, int(pair.distances(pose).max()))
    stride = 1
    if parity:
        # Every allowed turn makes one 4-cycle among the two-sticker cubie slots.
        pi = pdb.pose_slot[pose[pdb.edge_pieces]]
        inversion_count = np.triu(pi[:, None] > pi[None, :], k=1).sum()
        lower += int((inversion_count - lower) % 2)
        stride = 2
    expanded = calls = 0
    logits = {}

    def dfs(colors, current, left, last, depth):
        nonlocal expanded, calls
        key = colors.tobytes()
        suffix = perimeter.get(key)
        if suffix is not None:
            return suffix if len(suffix) <= left else None
        if left <= radius:
            return None
        expanded += 1
        acts = np.flatnonzero(cube.allowed[last])
        candidates = pdb.move[acts[:, None], current]
        dist = pdb.dist[pdb.piece_ids, candidates]
        keep = pdb.h(dist) <= left - 1
        if not keep.any():
            return None
        acts, candidates, dist = acts[keep], candidates[keep], dist[keep]
        if pair is not None:
            joint = pair.distances(candidates)
            keep = joint.max(-1) <= left - 1
            if not keep.any():
                return None
            acts, candidates, dist, joint = (
                acts[keep],
                candidates[keep],
                dist[keep],
                joint[keep],
            )
        children = colors[cube.gather[acts]]
        pure = weight == 1 and (scope == "all" or depth == 0)
        if pure:
            classical = None
        elif scorer is not None and len(acts) == 1:
            classical = np.zeros(1)
        elif scorer is not None:
            classical = scorer(
                current, candidates, dist, joint if pair is not None else None
            )
        elif metric.startswith("pair"):
            one = np.square(dist).sum(-1)
            if metric == "pair_sum":
                classical = joint.sum(-1)
            elif metric == "pair_square":
                classical = np.square(joint).sum(-1)
            elif metric == "pair_both":
                classical = ranks(one) + ranks(np.square(joint).sum(-1))
            else:
                raise ValueError(metric)
        else:
            classical = order_scores(metric, dist, (children == cube.solved).sum(-1))
        scores = classical if classical is not None else np.zeros(len(acts))
        if weight and len(acts) > 1 and (scope == "all" or depth == 0):
            if key not in logits:
                logits[key] = guide(colors)
                calls += 1
            neural = -logits[key][acts]
            scores = (
                neural
                if pure
                else (1 - weight) * ranks(classical) + weight * ranks(neural)
            )
        for i in np.argsort(scores, kind="stable"):
            a = int(acts[i])
            answer = dfs(children[i], candidates[i], left - 1, a, depth + 1)
            if answer is not None:
                return (a,) + answer
        return None

    for limit in range(lower, cap + 1, stride):
        path = dfs(state, pose, limit, cube.M, 0)
        if path is not None:
            assert len(path) == limit
            return dict(
                ids=path,
                expanded=expanded,
                gnn_calls=calls,
                seconds=time.perf_counter() - start,
                lower=lower,
            )
    raise RuntimeError("upper search bound exceeded")
