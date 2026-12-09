"""Evaluate the trained ring networks with explicit PyG graphs and message passing.

The dense training loop uses the shared eight-node ring to vectorize shifts.
This equivalent implementation uses PyG's directed edge representation, batched
graph offsets, source-to-target propagation and graph-level mean pooling.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
import torch_geometric
from torch_geometric.data import Batch, Data
from torch_geometric.nn import MessagePassing, global_mean_pool

from train import HERE, WIDTH, RingValue, cubie_features, metrics
from rank import ProfileValue, profiles


def as_graph(nodes):
    destination = torch.arange(8)
    source = torch.cat(((destination - 1) % 8, (destination + 1) % 8))
    edges = torch.stack((source, destination.repeat(2)))
    direction = torch.arange(2).repeat_interleave(8)
    return Data(x=nodes, edge_index=edges, direction=direction)


class RingLayer(MessagePassing):
    """Each slot receives distinct messages from its two physical neighbors."""
    def __init__(self, weights):
        super().__init__(aggr="add")
        self.weights = weights

    def forward(self, x, edge_index, direction):
        w_self, _, _ = self.weights.weight.split(WIDTH, dim=1)
        update = F.linear(x, w_self, self.weights.bias)
        update = update + self.propagate(edge_index, x=x, direction=direction)
        return x + update.relu()

    def message(self, x_j, direction):
        _, w_left, w_right = self.weights.weight.split(WIDTH, dim=1)
        return torch.where(direction[:, None] == 0, F.linear(x_j, w_left), F.linear(x_j, w_right))


class ExplicitRing(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.embed = model.embed
        layers = model.update if isinstance(model, RingValue) else model.layers
        self.layers = nn.ModuleList(RingLayer(layer) for layer in layers)
        self.head = model.head
        self.profile_first = isinstance(model, ProfileValue)

    def forward(self, batch, pdb):
        h = self.embed(batch.x).relu()
        for layer in self.layers:
            h = layer(h, batch.edge_index, batch.direction)
        pooled = global_mean_pool(h, batch.batch)
        readout = [pdb, pooled] if self.profile_first else [pooled, pdb]
        return self.head(torch.cat(readout, dim=1)).squeeze(-1)


def score_graphs(dense, batches, features):
    explicit = ExplicitRing(dense).eval()
    return torch.cat([explicit(batch, features[j:j + batch.num_graphs])
                      for j, batch in zip(range(0, len(features), 512), batches)])


def check(values, dense_values, truth):
    expected = torch.from_numpy(dense_values)
    torch.testing.assert_close(values, expected, atol=2e-5, rtol=1e-5)
    return dict(test=metrics(values, truth), max_abs_difference=(values - expected).abs().max().item())


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    args = parser.parse_args()
    torch.set_num_threads(2)
    cache = args.root / "cache"
    with np.load(cache / "graph.npz") as graph:
        n = len(graph["distance"])
        test = np.random.default_rng(224).permutation(n)[int(0.8 * n):]
        truth = torch.from_numpy(graph["distance"][test].astype("float32"))
        nodes = cubie_features(graph["states"][test])
        context = profiles(graph)[0][test]
        pdb = torch.tensor(np.stack((graph["corner_distance"][test], graph["edge_distance"][test]), axis=1)).float()
    batches = [Batch.from_data_list([as_graph(x) for x in subset]) for subset in nodes.split(512)]
    checks = {}
    with np.load(cache / "predictions.npz") as reference:
        for key in reference.files:
            if not key.startswith(("gnn_", "direct_")):
                continue
            dense = RingValue()
            dense.load_state_dict(torch.load(cache / f"{key}.pt", weights_only=True, map_location="cpu"))
            features = pdb / 4 if key.startswith("gnn") else torch.zeros_like(pdb)
            offset = pdb.max(1).values if key.startswith("gnn") else torch.zeros(len(test))
            value = score_graphs(dense, batches, features) + offset
            checks[key] = check(value, reference[key][test], truth)
    ranking = json.loads((args.root / "results/ranking.json").read_text())["runs"]
    with np.load(cache / "ranking.npz") as reference:
        for key in ranking:
            if key.startswith(("rank_flat", "rank_nomsg", "rank_cubiemlp")):
                continue
            dense = ProfileValue(context.shape[1], graph=True)
            dense.load_state_dict(torch.load(cache / f"{key}.pt", weights_only=True, map_location="cpu"))
            raw = score_graphs(dense, batches, context)
            slope, intercept = ranking[key]["calibration"]
            value = raw * slope + intercept
            value[test == 0] = 0
            checks[key] = check(value, reference[key][test], truth)
    required = {f"{kind}_{seed}" for kind in ("gnn", "direct", "rank", "rank_mse") for seed in range(3)}
    if checks.keys() != required:
        raise ValueError(f"missing graph checkpoints {required.difference(checks)}")
    report = dict(test_states=len(test), torch=torch.__version__, pyg=torch_geometric.__version__, runs=checks)
    (args.root / "results/pyg.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v["max_abs_difference"] for k, v in checks.items()}))


if __name__ == "__main__":
    main()
