"""A PyTorch Geometric reference for the cube pattern–continuation graph.

Run without arguments for a deterministic two-direction and gradient test.
Pass --cache PATH --learner PATH/learner.py --checkpoint PATH/model.pt for the
same check on official scramble positions and a trained model. --out writes JSON.
"""

import argparse
import importlib.util
import json
from pathlib import Path

import torch
from torch_geometric import __version__ as pyg_version
from torch_geometric.nn import MessagePassing


class TypedMean(MessagePassing):
    """Compute a separate incoming mean for improving, neutral, worsening edges."""

    def __init__(self):
        super().__init__(aggr="mean", flow="source_to_target", node_dim=0)

    def forward(self, source, delta, to_pattern):
        # delta[g,c,p] = distance after continuation c minus distance before c.
        graphs, turns, patterns = delta.shape
        nsrc, ndst = (turns, patterns) if to_pattern else (patterns, turns)
        hidden = source.size(-1)
        source = source.reshape(graphs * nsrc, hidden)
        means = []
        for kind in (delta < 0, delta == 0, delta > 0):
            g, c, p = kind.nonzero(as_tuple=True)
            src, dst = (c, p) if to_pattern else (p, c)
            # Disjoint indexing guarantees that candidates cannot exchange messages.
            edges = torch.stack((g * nsrc + src, g * ndst + dst))
            mean = self.propagate(edges, x=(source, None),
                                  size=(graphs * nsrc, graphs * ndst))
            means.append(mean.reshape(graphs, ndst, hidden))
        return torch.cat(means, dim=-1)


def dense_reference(source, delta, to_pattern):
    relation = torch.stack((delta < 0, delta == 0, delta > 0), dim=1).to(source)
    axis = 2 if to_pattern else 3
    weight = relation / relation.sum(axis, keepdim=True).clamp_min(1)
    if to_pattern:
        weight = weight.transpose(-1, -2)
    return (weight @ source[:, None]).transpose(1, 2).flatten(2)


def randomized_check(layer):
    torch.manual_seed(224)
    delta = torch.randint(-1, 2, (3, 15, 6))
    delta[0] = 0  # Every node lacks both improving and worsening neighbors.
    results = {}
    for name, feature_count, to_pattern in (("to_pattern", 15, True), ("to_turn", 6, False)):
        source = torch.randn(3, feature_count, 7, dtype=torch.double, requires_grad=True)
        dense = dense_reference(source, delta, to_pattern)
        sparse = layer(source, delta, to_pattern)
        weights = torch.randn_like(dense)
        grad_dense = torch.autograd.grad(dense, source, weights)[0]
        grad_sparse = torch.autograd.grad(sparse, source, weights)[0]
        torch.testing.assert_close(dense, sparse, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(grad_dense, grad_sparse, rtol=1e-12, atol=1e-12)
        results[name] = dict(forward_max_abs=(dense-sparse).abs().max().item(),
                             gradient_max_abs=(grad_dense-grad_sparse).abs().max().item())
    return results


@torch.inference_mode()
def official_check(layer, args):
    import numpy as np
    module = importlib.util.spec_from_file_location("witness_learner", args.learner)
    learner = importlib.util.module_from_spec(module)
    module.loader.exec_module(learner)
    ck = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    assert ck["mode"] == "graph"
    net = learner.Ranker("graph", ck["width"]).eval()
    net.load_state_dict(ck["state"])
    raw = np.load(args.cache / "extra-x.npy", mmap_mode="r")
    idx = np.linspace(0, len(raw) - 1, 64, dtype=int)
    x = torch.from_numpy(raw[idx].copy()).float()
    delta = (x[:, :, 1:] - x[:, :, :1]).flatten(0, 1)
    state, errors = {}, {}

    def capture(name):
        def hook(_module, _args, output):
            state[name] = output
        return hook

    def replace(name, source_name, to_pattern):
        def hook(_module, inputs):
            own, original = inputs[0].split([ck["width"], 3 * ck["width"]], dim=-1)
            sparse = layer(state[source_name], delta, to_pattern)
            torch.testing.assert_close(original, sparse, rtol=5e-5, atol=2e-5)
            errors[name] = (sparse - original).abs().max().item()
            return (torch.cat([own, sparse], -1),)
        return hook

    dense_logits = net(x)
    # The reverse pass reads the *updated* pattern embedding (residual included).
    def remember_updated(_module, inputs, output):
        state["updated"] = inputs[0][..., :ck["width"]] + output

    hooks = [net.cont.register_forward_hook(capture("turn")),
             net.pattern_out.register_forward_pre_hook(replace("to_pattern", "turn", True)),
             net.pattern_out.register_forward_hook(remember_updated),
             net.cont_out.register_forward_pre_hook(replace("to_turn", "updated", False))]
    try:
        sparse_logits = net(x)
    finally:
        for h in hooks:
            h.remove()
    torch.testing.assert_close(sparse_logits, dense_logits, rtol=5e-5, atol=2e-5)
    agree = (sparse_logits.argmax(-1) == dense_logits.argmax(-1)).sum().item()
    assert agree == len(idx)
    meta = np.load(args.cache / "meta.npz")
    return dict(split="extra (official competition scrambles)", input_rows=len(raw),
                selection="64 evenly spaced rows including both endpoints",
                positions=len(idx), candidate_graphs=len(delta), edge_count=len(delta)*15*6,
                checkpoint=args.checkpoint.name, width=ck["width"],
                first_scramble_id=str(meta["ids"][idx[0]]), last_scramble_id=str(meta["ids"][idx[-1]]),
                type_edge_counts=[int(mask.sum()) for mask in (delta < 0, delta == 0, delta > 0)],
                message_max_abs=errors, logit_max_abs=(sparse_logits-dense_logits).abs().max().item(),
                identical_top_moves=agree)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("cache", "learner", "checkpoint", "out"):
        parser.add_argument("--" + option, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    layer = TypedMean()
    result = dict(pytorch=torch.__version__, pyg=pyg_version, synthetic=randomized_check(layer))
    if any((args.cache, args.learner, args.checkpoint)):
        if not all((args.cache, args.learner, args.checkpoint)):
            parser.error("--cache, --learner, and --checkpoint must be supplied together")
        result["official"] = official_check(layer, args)
    output = json.dumps(result, indent=2) + "\n"
    if args.out:
        args.out.write_text(output)
    print(output, end="")
