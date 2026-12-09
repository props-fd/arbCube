"""Exact-shell action ranking and frozen-path interventions for 3D to 4D transfer."""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import platform
import sys
import time
import zipfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SHELL_SIZES = (48, 256, 512, 512)
INTERVENTION_SEEDS = (19, 31, 47)
RANDOM_WEIGHT_SEEDS = (3, 7, 11)


def oracle(cube):
    """Complete graph-metric balls around solved through depth three, without pruning."""
    start = cube.solved.astype(np.uint8).tobytes()
    distances = {start: 0}
    shells = [[start]]
    for depth in range(1, 4):
        frontier = []
        for node in shells[-1]:
            successors = np.frombuffer(node, np.uint8)[cube.gather]
            for row in successors:
                key = row.tobytes()
                if key not in distances:
                    distances[key] = depth
                    frontier.append(key)
        shells.append(frontier)
    return distances, shells


def descent_set(cube, state, depth, distances):
    return np.array([distances.get(row.tobytes(), -1) == depth - 1 for row in state[cube.gather]])


def make_data(cube, seed):
    rng = np.random.default_rng(seed)
    distances, shells = oracle(cube)
    states, depth_labels, is_good = [], [], []
    for depth, size in enumerate(SHELL_SIZES, 1):
        if depth < 4:
            selection = rng.choice(len(shells[depth]), min(size, len(shells[depth])), replace=False)
            for idx in selection:
                s = np.frombuffer(shells[depth][idx], np.uint8)
                states.append(s)
                depth_labels.append(depth)
                is_good.append(descent_set(cube, s, depth, distances))
        else:
            # Uniform radius-3 parent and uniform move. A radius-4 state y is
            # proposed by k(y) parent/move pairs, one per descending action.
            # Accept with 1/k(y) to obtain uniformly sampled distinct states.
            accepted = set()
            while len(accepted) < size:
                p = shells[3][rng.integers(len(shells[3]))]
                s = np.frombuffer(p, np.uint8)[cube.gather[rng.integers(cube.M)]]
                key = s.tobytes()
                if key in distances or key in accepted:
                    continue
                good = descent_set(cube, s, 4, distances)
                if rng.random() < 1 / good.sum():
                    accepted.add(key)
                    states.append(s)
                    depth_labels.append(4)
                    is_good.append(good)
    if not np.vstack(is_good).any(axis=1).all():
        raise AssertionError("missing an optimal first move")
    return np.stack(states), np.array(depth_labels), np.stack(is_good), list(map(len, shells))


def permutation(graph, seed):
    """Shuffle slots within the same visible-facet-count, fixedness and degree class."""
    rng = np.random.default_rng(seed)
    groups = np.stack([graph.k.numpy(), graph.static[:, 2].numpy(),
                       (graph.A_static[0] > 0).sum(1).numpy()], axis=1)
    order = np.arange(len(groups))
    for signature in np.unique(groups, axis=0):
        ids = rng.permutation(np.flatnonzero((groups == signature).all(axis=1)))
        order[ids] = np.roll(ids, 1)
    return torch.from_numpy(order)


class Intervention:
    def __init__(self, graph, seed, zero_delta):
        self.original, self.zero_delta = graph, zero_delta
        self.home = None
        self.A_static = graph.A_static
        if seed is not None:
            adj = permutation(graph, seed)
            self.home = permutation(graph, seed + 1000)
            self.A_static = graph.A_static[:, adj][:, :, adj]

    def __getattr__(self, name):
        return getattr(self.original, name)

    def features(self, s):
        x, home, delta = self.original.features(s)
        if self.home is not None:
            home = home[:, self.home]
        return x, home, torch.zeros_like(delta) if self.zero_delta else delta


def tie_metrics(scores, good, k):
    # An action within 1e-6 of the kth score shares the random tie break.
    cutoff = np.sort(scores, axis=1)[:, -k, None]
    above = scores > cutoff + 1e-6
    equal = abs(scores - cutoff) <= 1e-6
    # Probability that at least one decreasing action is in the chosen top k.
    count = equal.sum(1)
    failures = (equal & ~good).sum(1)
    slots = k - above.sum(1)
    miss = np.ones(len(scores))
    for i in range(k):
        miss *= np.where(i < slots, np.maximum(0, failures - i) / np.maximum(1, count - i), 1)
    return np.where((good & above).any(1), 1.0, 1.0 - miss)


@torch.inference_mode()
def evaluate(model, graph, states, good, batch_size):
    logits = []
    for i in range(0, len(states), batch_size):
        s = torch.from_numpy(states[i:i + batch_size]).long()
        if model is None:
            _, _, pair = graph.features(s)
            # Positive reward for reducing distance to home and increasing the
            # fraction of stickers on their correct facet, averaged over slots
            # in the move. Use the normalized terms defined by the archive.
            scores = (pair[:, :, 1] - pair[:, :, 0]) @ graph.pool.T
        else:
            scores = model(graph, s)[1]
        logits.append(scores.numpy())
    scores = np.vstack(logits)
    if not np.isfinite(scores).all():
        raise ValueError("non-finite policy scores")
    return np.column_stack([tie_metrics(scores, good, k) for k in (1, 3)])


def count_cubies(cube, states, good):
    """Rank by fully solved cubies after a move, breaking ties by correct stickers."""
    order = np.argsort(cube.slot_of)
    starts = np.flatnonzero(np.r_[True, np.diff(cube.slot_of[order]) != 0])
    rows = []
    for i in range(0, len(states), 64):
        own = states[i:i+64, cube.gather[:, order]] == cube.solved[order]
        solved_cubies = np.logical_and.reduceat(own, starts, axis=2).sum(2)
        rows.append(solved_cubies * (len(order) + 1) + own.sum(2))
    scores = np.vstack(rows)
    return np.column_stack([tie_metrics(scores, good, k) for k in (1, 3)])


def summary(values, depth):
    per_depth = np.stack([values[depth == d].mean(0) for d in range(1, 5)])
    return dict(equal_depth_mean=per_depth.mean(0).tolist(), per_depth=per_depth.tolist())


def paired_interval(delta, depth):
    """Stratified paired-state bootstrap conditional on the fitted checkpoint/interventions."""
    rng = np.random.default_rng(492)
    means = []
    for d in range(1, 5):
        x = delta[depth == d]
        means.append(rng.choice(x, size=(2000, len(x)), replace=True).mean(1))
    boot = np.mean(means, axis=0)
    return dict(mean=float(np.mean([delta[depth == d].mean() for d in range(1, 5)])),
                ci95=np.quantile(boot, [0.025, 0.975]).tolist())


def run(archive, output, batch_size):
    # Import the original engine/model source directly from the repository's zip.
    sys.path.insert(0, str(archive.resolve()) + "/cubetransfer")
    from cube import Cube
    from gnn import Graph, GNN

    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    with zipfile.ZipFile(archive) as z:
        paths = ["cube.py", "gnn.py", "out_slot/gnn_333.pt", "out_slot/pretrain.json"]
        source = {p: hashlib.sha256(z.read("cubetransfer/" + p)).hexdigest() for p in paths}
        frozen = GNN().eval()
        frozen.add_puzzle("333")
        blob = io.BytesIO(z.read("cubetransfer/out_slot/gnn_333.pt"))
        frozen.load_state_dict(torch.load(blob, weights_only=True, map_location="cpu"))
    result = dict(source_sha256=source, torch=torch.__version__, numpy=np.__version__,
                  python=platform.python_version(), hardware=platform.machine(),
                  metric="QTM in fixed frame", metrics=["top1", "top3"], puzzles={})
    for shape, seed in (("333", 77401), ("3333", 99217)):
        clock = time.perf_counter()
        cube = Cube(shape)
        graph = Graph(cube, "cpu")
        states, depths, good, shell_counts = make_data(cube, seed)
        metadata = dict(seed=seed, exact_shell_cardinalities=shell_counts, moves=cube.M,
                        sampled_counts=np.bincount(depths)[1:].tolist(), evaluations={})
        print(shape, metadata["sampled_counts"], shell_counts, flush=True)
        raw = {}
        raw["uniform"] = np.column_stack([tie_metrics(np.zeros_like(good, dtype=float), good, k) for k in (1, 3)])
        raw["cubie_count"] = count_cubies(cube, states, good)
        raw["physical"] = evaluate(None, graph, states, good, batch_size)
        raw["frozen"] = evaluate(frozen, graph, states, good, batch_size)
        raw["no_delta"] = evaluate(frozen, Intervention(graph, None, True), states, good, batch_size)
        groups = {}
        overlap = []
        for name, seeds, ablate in (("rewired", INTERVENTION_SEEDS, False),
                                    ("rewired_no_delta", INTERVENTION_SEEDS, True),
                                    ("random", RANDOM_WEIGHT_SEEDS, False)):
            keys = []
            for s in seeds:
                key = f"{name}_{s}"
                keys.append(key)
                if name == "random":
                    torch.manual_seed(s)
                    net = GNN().eval()
                    net.add_puzzle("333")
                    variant = graph
                else:
                    net = frozen
                    variant = Intervention(graph, s, ablate)
                    if not ablate:
                        same = ((variant.A_static > 0) & (graph.A_static > 0)).sum() / (graph.A_static > 0).sum()
                        overlap.append(float(same))
                raw[key] = evaluate(net, variant, states, good, batch_size)
            groups[name] = np.mean([raw[k] for k in keys], axis=0)
        metadata["rewired_original_static_edge_fractions"] = overlap
        variants = {**raw, **groups}
        metadata["evaluations"] = {k: summary(a, depths) for k, a in variants.items()}
        metadata["frozen_minus_top1"] = {k: paired_interval(variants["frozen"][:, 0] - variants[k][:, 0], depths)
                                          for k in ("uniform", "physical", "cubie_count", "random", "no_delta", "rewired", "rewired_no_delta")}
        metadata["interaction_top1"] = paired_interval((variants["frozen"] - variants["rewired"] -
                                                         variants["no_delta"] + variants["rewired_no_delta"])[:, 0], depths)
        metadata["seconds"] = time.perf_counter() - clock
        result["puzzles"][shape] = metadata
        np.savez_compressed(output / f"{shape}.npz", states=states, depths=depths, good=good, **raw)
        (output / "geometry.json").write_text(json.dumps(result, indent=2) + "\n")
        print(shape, {k: round(metadata["evaluations"][k]["equal_depth_mean"][0], 3) for k in
                      ("frozen", "physical", "cubie_count", "random", "rewired", "no_delta", "rewired_no_delta")}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--output", type=Path, default=HERE / "results")
    p.add_argument("--batch", type=int, default=32)
    a = p.parse_args()
    run(a.archive, a.output, a.batch)
