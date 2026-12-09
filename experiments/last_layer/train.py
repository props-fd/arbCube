"""Train cubie value estimators for last-layer macro search.

Run build_graph.py first. The node order alternates corner and edge slots clockwise as
seen from U. Each cubie's home slot and orientation are decoded from stickers.
Both pattern databases are computed on their individual abstractions. The full
graph distance is a supervised target and is never a neural-network input.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import platform
import sys
import time

import numpy as np
import torch
from torch import nn

from upstream import UPSTREAM

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(UPSTREAM))
from cube import parity  # noqa: E402

RING = [0, 1, 2, 5, 8, 7, 6, 3]
WIDTH = 24
FEATURES = 19  # slot one-hot, home slot one-hot, orientation one-hot
KINDS = ("gnn", "direct", "mlp", "nomsg")


def cubie_features(states):
    corners, edges = parity.slots()
    by_top = {int(slot[0]): slot for slots in (corners, edges) for slot in slots if slot[0] < 9}
    ring = [by_top[top] for top in RING]
    solved = np.repeat(np.arange(6), 9)
    key_to_home = {tuple(sorted(solved[slot])): i for i, slot in enumerate(ring)}
    features = np.zeros((len(states), 8, FEATURES), dtype=np.float32)
    features[:, :, :8] = np.eye(8)
    for i, slot in enumerate(ring):
        colors = states[:, slot]
        # Encode each unordered set as a bit mask. Last-layer cubies always
        # contain exactly one U sticker, so its index encodes flip or twist.
        mask = np.add.reduce(np.left_shift(1, colors.astype(np.int32)), axis=1)
        lookup = np.full(64, -1)
        for key, home in key_to_home.items():
            lookup[sum(1 << int(c) for c in key)] = home
        home = lookup[mask]
        if np.any(home < 0) or np.any((colors == 0).sum(axis=1) != 1):
            raise ValueError("expected U-layer cubies above solved F2L")
        orientation = (colors == 0).argmax(axis=1)
        features[np.arange(len(states)), i, 8 + home] = 1
        features[np.arange(len(states)), i, 16 + orientation] = 1
    return torch.from_numpy(features)


class RingValue(nn.Module):
    def __init__(self, messages=True):
        super().__init__()
        self.messages = messages
        self.embed = nn.Linear(FEATURES, WIDTH)
        self.update = nn.ModuleList(nn.Linear(3 * WIDTH, WIDTH) for _ in range(2))
        self.head = nn.Sequential(nn.Linear(WIDTH + 2, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, nodes, pdb):
        h = self.embed(nodes).relu()
        for update in self.update:
            left = h.roll(1, dims=1) if self.messages else h
            right = h.roll(-1, dims=1) if self.messages else h
            h = h + update(torch.cat((h, left, right), dim=-1)).relu()
        return self.head(torch.cat((h.mean(1), pdb), -1)).squeeze(-1)


class FlatValue(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(8 * FEATURES + 2, 27), nn.ReLU(),
                                  nn.Linear(27, 27), nn.ReLU(), nn.Linear(27, 1))

    def forward(self, nodes, pdb):
        return self.head(torch.cat((nodes.flatten(1), pdb), -1)).squeeze(-1)


def metrics(prediction, truth):
    error = prediction - truth
    return dict(mae=float(error.abs().mean()), rmse=float(error.square().mean().sqrt()),
                bias=float(error.mean()), rounded_accuracy=float((prediction.round() == truth).float().mean()))


def depth_metrics(pred, truth):
    result = {}
    for depth in torch.unique(truth):
        mask = truth == depth
        result[str(int(depth))] = dict(count=int(mask.sum()), **metrics(pred[mask], truth[mask]))
    return result


def constant_metrics(truth, train, test):
    return {label: dict(value=float(value), **metrics(torch.full_like(truth[test], value), truth[test]))
            for label, value in (("train_median", truth[train].median()), ("train_mean", truth[train].mean()))}


@torch.no_grad()
def estimate(model, nodes, pdb, base, indices):
    model.eval()
    return torch.cat([model(nodes[j], pdb[j]) + base[j] for j in indices.split(1024)])


def fit(kind, seed, nodes, pdb, lower, truth, split, epochs, batch):
    train, val, test = split
    torch.manual_seed(seed)
    # The same order of training states per epoch for every model at a given seed.
    shuffle = torch.Generator().manual_seed(347 + seed)
    model = FlatValue() if kind == "mlp" else RingValue(kind != "nomsg")
    if kind == "direct":
        base, features = torch.zeros_like(lower), torch.zeros_like(pdb)
    else:
        base, features = lower, pdb / 4
    target = truth - base
    opt = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.0001)
    history, best, best_epoch = [], float("inf"), None
    clock = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for j in train[torch.randperm(len(train), generator=shuffle)].split(batch):
            y = model(nodes[j], features[j])
            loss = (y - target[j]).square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += float(loss.detach()) * len(j)
        val_mae = float((estimate(model, nodes, features, base, val) - truth[val]).abs().mean())
        history.append(dict(epoch=epoch, train_mse=loss_sum / len(train), validation_mae=val_mae))
        if val_mae < best:
            best, best_epoch, best_state = val_mae, epoch, deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    pred = estimate(model, nodes, features, base, torch.arange(len(nodes)))
    return pred.numpy(), best_state, dict(seed=seed, parameters=sum(p.numel() for p in model.parameters()),
                                          selected_epoch=best_epoch, validation_mae=best,
                                          test=metrics(pred[test], truth[test]), by_depth=depth_metrics(pred[test], truth[test]),
                                          epochs=history,
                                          seconds=time.perf_counter() - clock)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, default=HERE / "cache/graph.npz")
    parser.add_argument("--output", type=Path, default=HERE)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--models", nargs="+", choices=KINDS, default=list(KINDS))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    with np.load(args.graph) as graph:
        nodes = cubie_features(graph["states"])
        truth = torch.tensor(graph["distance"], dtype=torch.float32)
        pdb = torch.tensor(np.stack([graph["corner_distance"], graph["edge_distance"]], axis=1),
                           dtype=torch.float32)
    lower = pdb.max(1).values
    if torch.any(lower > truth) or truth[0] != 0:
        raise ValueError("invalid PDB bound or goal")
    n = len(nodes)
    order = np.random.default_rng(224).permutation(n)
    split = [torch.from_numpy(i) for i in np.split(order, [int(0.7 * n), int(0.8 * n)])]
    preds, runs = {}, {}
    report = dict(protocol=dict(split_seed=224, split_sizes=[len(i) for i in split],
                                split_sha256=hashlib.sha256(order.astype("<i8").tobytes()).hexdigest(),
                                graph_sha256=hashlib.sha256(args.graph.read_bytes()).hexdigest(),
                                epochs=args.epochs, batch=args.batch, threads=args.threads,
                                optimizer="AdamW(lr=0.003, weight_decay=0.0001)", criterion="MSE",
                                selection="lowest validation MAE", numpy=np.__version__,
                                torch=torch.__version__, python=platform.python_version()),
                  pdb_only_test=metrics(lower[split[2]], truth[split[2]]),
                  constant_test=constant_metrics(truth, split[0], split[2]), runs=runs)
    cache, results = args.output / "cache", args.output / "results"
    cache.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for kind in args.models:
            key = f"{kind}_{seed}"
            pred, weights, runs[key] = fit(kind, seed, nodes, pdb, lower, truth, split, args.epochs, args.batch)
            torch.save(weights, cache / f"{key}.pt")
            preds[key] = pred
            print(key, runs[key]["test"], round(runs[key]["seconds"], 1), flush=True)
            with (cache / "predictions.partial.npz").open("wb") as handle:
                np.savez_compressed(handle, **preds)
            (cache / "predictions.partial.npz").replace(cache / "predictions.npz")
            (results / "training.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
