"""Express the deployed typed pattern update in PyTorch Geometric and check its logits."""

import json
import torch
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing

from train import Model, base_score, inputs
from engine import HERE, build, features, from_moves


def relation_graphs(model):
    graphs = []
    for adjacency in model.adj:
        target, source = torch.nonzero(adjacency, as_tuple=True)
        graphs.append(
            Data(
                edge_index=torch.stack([source, target]),
                edge_weight=adjacency[target, source],
                num_nodes=15,
            )
        )
    return graphs


class PatternMessages(MessagePassing):
    def __init__(self):
        super().__init__(aggr="add", node_dim=-2)

    def forward(self, x, edge_index, edge_weight):
        return self.propagate(edge_index, x=x, edge_weight=edge_weight, size=(15, 15))

    def message(self, x_j, edge_weight):
        return x_j * edge_weight[:, None]


def sparse_scores(model, x):
    h = inputs(x)
    identity = model.ident.expand(*h.shape[:2], 15, 15)
    node = F.gelu(model.enc(torch.cat([h, identity], dim=-1)))
    layer = PatternMessages()
    messages = [
        layer(node, g.edge_index, g.edge_weight) for g in relation_graphs(model)
    ]
    node = node + model.message(torch.cat([node, *messages], dim=-1))
    pooled = torch.cat([node.mean(-2), node.amax(-2), node.amin(-2)], dim=-1)
    return base_score(x) + model.out(pooled).squeeze(-1)


def check():
    torch.set_num_threads(2)
    model = Model("typed_graph").eval()
    checkpoint = torch.load(
        HERE / "results/typed_graph.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["state"])
    with (HERE.parent / "data/wca_benchmark.jsonl").open() as f:
        states = [from_moves(row["scramble_moves"]) for row in map(json.loads, f)]
    x = torch.from_numpy(features(build(), states)).float()
    with torch.no_grad():
        sparse = sparse_scores(model, x)
        dense = model(x)
    torch.testing.assert_close(sparse, dense, atol=0.00002, rtol=0.00001)
    print(
        f"{len(states)} official starts, {dense.numel()} logits, maximum absolute difference {float((dense - sparse).abs().max()):.2g}."
    )


if __name__ == "__main__":
    check()
