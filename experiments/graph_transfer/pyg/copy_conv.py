"""Sparse sticker-copy attention for a signed move on a higher-dimensional cube."""

from copy import deepcopy

import torch
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax


class StickerCopyConv(MessagePassing):
    """Aggregate observed sender colors with learned, destination-normalized attention."""

    def __init__(self, fitted):
        super().__init__(aggr="add", flow="source_to_target", node_dim=0)
        self.query = deepcopy(fitted.query)
        self.key = deepcopy(fitted.key)

    def forward(self, coords, colors, edge_index):
        source, destination = edge_index
        queries = self.query(coords / 3)
        keys = self.key(coords / 3)
        score = (queries[destination] * keys[source]).sum(-1) / queries.size(-1) ** 0.5
        weights = softmax(score, destination, num_nodes=len(coords))
        out = self.propagate(
            edge_index, x=colors, weight=weights, size=(len(coords), len(coords))
        )
        return out, weights

    def message(self, x_j, weight):
        return weight[:, None] * x_j


def action_graph(cube, action, blocks, descriptors):
    """Build only edges inside the turn's candidate blocks, with self loops elsewhere."""
    n = len(cube.pos)
    coords = torch.zeros((n, 2))
    active = torch.zeros(n, dtype=torch.bool)
    sources, destinations = [], []
    groups = []
    for ids, canonical in blocks(
        cube.pos, cube.slots[cube.slot_of], descriptors(cube)[action]
    ):
        ids = torch.as_tensor(ids)
        assert not active[ids].any()
        active[ids] = True
        coords[ids] = torch.tensor(canonical, dtype=torch.float32)
        sources.append(ids.repeat(len(ids)))
        destinations.append(ids.repeat_interleave(len(ids)))
        groups.append((ids, canonical))
    idle = torch.where(~active)[0]
    sources.append(idle)
    destinations.append(idle)
    return coords, torch.stack((torch.cat(sources), torch.cat(destinations))), groups
