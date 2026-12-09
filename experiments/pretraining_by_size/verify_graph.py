"""Express the optimized graph features in PyTorch Geometric and check agreement."""
from pathlib import Path
import argparse
import json

import numpy as np
import torch
from torch.nn import functional as F
from torch_geometric.data import Data
from torch_geometric.nn import MessagePassing, global_mean_pool

HERE = Path(__file__).resolve().parent


class NeighborAgreement(MessagePassing):
    """Count agreeing and total immediate neighbors at every sticker."""
    def __init__(self):
        super().__init__(aggr="add")

    def forward(self, color, edge_index):
        counts = self.propagate(edge_index, color=color[:, None])
        agree, degree = counts.unbind(dim=1)
        return (2 * agree >= degree).long()

    def message(self, color_i, color_j):
        agrees = (color_i == color_j).long()
        return torch.cat((agrees, torch.ones_like(agrees)), dim=1)


def relation(anchor_color, partner_color, home):
    """Classify the contact using correctness and equality in a fixed frame."""
    anchor_home = anchor_color == home
    partner_home = partner_color == home
    return torch.where(anchor_home, (~partner_home).long(),
                       torch.where(partner_home, 2, 3 + (anchor_color != partner_color).long()))


def graph_inputs(cube, state):
    """Build the physical graph and compute the shared first message pass once."""
    graph = Data(x=torch.as_tensor(state.copy(), dtype=torch.long),
                 edge_index=torch.as_tensor(cube.edges.copy(), dtype=torch.long),
                 num_nodes=len(state))
    return graph, NeighborAgreement()(graph.x, graph.edge_index)


def mean_histogram(classes, width):
    votes = F.one_hot(classes, num_classes=width).float()
    groups = torch.zeros(len(classes), dtype=torch.long)
    return global_mean_pool(votes, groups, size=1)[0]


def action_features(cube, graph, context, action):
    """Pool the messages crossing the selected layer and changes to moved stickers."""
    anchor, partner = torch.as_tensor(cube.cross_edges(action).copy(), dtype=torch.long)
    color = graph.x
    home = torch.as_tensor(cube.solved.copy(), dtype=torch.long)
    child = color[torch.as_tensor(cube.gather[action].copy(), dtype=torch.long)]
    before = relation(color[anchor], color[partner], home[anchor])
    after = relation(color[anchor], child[partner], home[anchor])
    group = 25 * context[anchor] + 5 * before + after
    edge_messages = mean_histogram(group, 50)
    moved = torch.as_tensor(cube.active(action).copy(), dtype=torch.long)
    def relative(stickers):
        c, h = stickers[moved], home[moved]
        return torch.where(c == h, 0, torch.where(c // 2 == h // 2, 1, 2))
    sticker_messages = mean_histogram(3 * relative(color) + relative(child), 9)
    return torch.cat((edge_messages, sticker_messages))


if __name__ == "__main__":
    from geometry.puzzle import Cube
    from models.scorer import ActionScorer, BUDGETS, SEEDS, RESULTS, checkpoint, score
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path)
    p.add_argument("--scaled", action="store_true", help="verify the larger-data checkpoints")
    args = p.parse_args()
    torch.set_num_threads(1)
    rows = []
    for dimension in (3, 4):
        for side in (2, 3, 4, 5):
            cube = Cube(side, dimension)
            rng = np.random.default_rng(31000 + 10 * side + dimension)
            maximum = 0.0
            logit_error = 0.0
            paths = ([RESULTS / f"source_{side}_seed{seed}.npz" for seed in SEEDS]
                     if dimension == 3 else [checkpoint(side, b, s, m) for b in BUDGETS
                                              for s in SEEDS for m in ("scratch", "transfer")])
            if dimension == 4:
                paths += [HERE / "models/exposure" / f"side{side}_{arm}_n32_steps320_seed{seed}.npz"
                          for seed in SEEDS for arm in ("transfer", "scratch")]
            if args.scaled:
                directory = HERE / "scaled" / ("source" if dimension == 3 else "results")
                pattern = f"side{side}_seed*.npz" if dimension == 3 else f"target*_{side}_*.npz"
                paths = sorted(directory.glob(pattern))
                expected = 3 if dimension == 3 else 18
                if len(paths) != expected:
                    raise ValueError(f"Expected {expected} large-data checkpoints in {directory} for side {side}, found {len(paths)}")
            scorers = []
            for path in paths:
                with np.load(path) as file:
                    w = dict(file)
                layer = ActionScorer(w["w1"].shape[0]).eval()
                with torch.no_grad():
                    layer.first.weight.copy_(torch.from_numpy(w["w1"].T))
                    layer.first.bias.copy_(torch.from_numpy(w["b1"]))
                    layer.last.weight.copy_(torch.from_numpy(w["w2"][None]))
                scorers.append((layer, w))
            for length in (0, 4, 8, 14):
                state = cube.solved.copy()
                for a in rng.integers(len(cube.gather), size=length):
                    state = state[cube.gather[a]]
                graph, context = graph_inputs(cube, state)
                reference = torch.stack([action_features(cube, graph, context, a)
                                         for a in range(len(cube.gather))]).numpy()
                fast = cube.features(state[None])[0]
                maximum = max(maximum, float(np.abs(reference-fast).max()))
                with torch.no_grad():
                    for layer, weights in scorers:
                        verified = layer(torch.from_numpy(reference)).numpy()
                        optimized = score(fast, weights)
                        logit_error = max(logit_error, float(np.abs(verified-optimized).max()))
            assert maximum < 1e-6 and logit_error < 3e-5, (side, dimension, maximum, logit_error)
            rows.append(dict(side=side, dimension=dimension, actions=len(cube.gather),
                             states=4, models=len(paths), max_abs_feature_difference=maximum,
                             max_abs_logit_difference=logit_error))
    result = json.dumps(rows, indent=2)
    if args.output:
        args.output.write_text(result+"\n")
    print(result)
