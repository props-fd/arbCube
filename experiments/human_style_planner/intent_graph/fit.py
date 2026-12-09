"""Fit candidate utilities using pair-configuration messages or matched unstructured controls."""

import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from features import HERE, macro_graph, observed_features


def onehot(ids, n):
    return np.eye(n, dtype=np.float32)[ids]


def data_arrays(tracks, raw, mask, graph):
    summary, maskid = observed_features(tracks, raw, mask, graph)
    local = np.concatenate(
        [onehot(raw[..., 6:12], 6).reshape(len(raw), 4, -1), summary], -1
    )
    return (
        torch.tensor(tracks.astype(np.int64)),
        torch.tensor(local),
        torch.tensor(mask),
    )


def graph_arrays(graph, rewire):
    edges, dist, _ = graph
    if rewire:
        perm = np.random.default_rng(8642).permutation(576)
        edges = np.argsort(perm)[edges[perm]]
    state = np.arange(576)
    x = np.concatenate(
        [onehot(state // 24, 24), onehot(state % 24, 24), dist[:1].T / 12.0], 1
    )
    # Different trigger types preserve the top, front/right slot, or remote slots.
    groups = np.concatenate((np.zeros(3, int), np.repeat(np.arange(1, 9), 3)))
    return (
        torch.tensor(edges, dtype=torch.long),
        torch.tensor(x, dtype=torch.float32),
        groups,
    )


def block(n, k, drop):
    return nn.Sequential(nn.Linear(n, k), nn.LayerNorm(k), nn.SiLU(), nn.Dropout(drop))


class TriggerChoice(nn.Module):
    def __init__(self, kind, dim, depth, drop, local_dim, graph):
        super().__init__()
        self.kind = kind
        self.depth = depth
        edges, x, _ = graph_arrays(graph, kind == "rewired")
        self.register_buffer("edges", edges)
        self.register_buffer("info", x)
        self.base = block(x.shape[1], dim, 0)
        self.update = nn.ModuleList([block(dim * 10, dim, 0) for _ in range(depth)])
        # All architectures see the ordered oriented corner and edge coordinates of every historical state.
        inputs = local_dim + 6 * 48
        if kind in ("graph", "rewired", "lookup"):
            inputs += dim * 6
        if kind == "flat":
            self.flat = nn.Sequential(
                block(inputs * 4, 144, drop), block(144, 80, drop), nn.Linear(80, 4)
            )
        else:
            self.case = nn.Sequential(block(inputs, 96, drop), block(96, 40, drop))
            self.out = nn.Sequential(block(80, 40, drop), nn.Linear(40, 1))

    def forward(self, tracks, local, mask):
        seq = F.one_hot(tracks // 24, 24).float().flatten(-2)
        seq = torch.cat([seq, F.one_hot(tracks % 24, 24).float().flatten(-2)], -1)
        feats = [local, seq]
        if self.kind in ("graph", "rewired", "lookup"):
            x = self.base(self.info)
            for op in self.update:
                if self.kind == "lookup":
                    all_neighbors = x[:, None, :].expand(-1, 9, -1)
                else:
                    h = x[self.edges].reshape(576, 9, 3, -1)
                    all_neighbors = h.mean(2)
                x = x + op(torch.cat([x, all_neighbors.flatten(1)], -1))
            feats.append(x[tracks].flatten(-2))
        inp = torch.cat(feats, -1)
        if self.kind == "flat":
            z = self.flat(inp.flatten(1))
        else:
            h = self.case(inp)
            avg = (h * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            z = self.out(torch.cat([h, avg[:, None, :].expand_as(h)], -1)).squeeze(-1)
        return z.masked_fill(~mask, -1e6)


def fit(args):
    data = np.load(args.data)
    tracks = np.load(args.tracks)
    graph = macro_graph()
    # Fit only on training subjects. Hyperparameters are selected by validation cross entropy.
    arr = data_arrays(tracks, data["features"], data["available"], graph)
    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    arr = [v.to(dev) for v in arr]
    y = torch.tensor(data["label"], device=dev)
    train, valid, test = [np.flatnonzero(data["split"] == k) for k in (0, 1, 2)]
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    trials = []
    for tag in args.trials:
        kind, dim, depth, drop = tag.split(":")
        dim, depth, drop = int(dim), int(depth), float(drop)
        for seed in args.seeds:
            ident = f"{kind}-{dim}-{depth}-{drop}-{seed}"
            file = out / (ident + ".pt")
            if file.exists():
                trials.append(json.loads((out / (ident + ".json")).read_text()))
                continue
            torch.manual_seed(seed)
            model = TriggerChoice(kind, dim, depth, drop, arr[1].shape[-1], graph).to(
                dev
            )
            opt = torch.optim.AdamW(model.parameters(), lr=0.0017, weight_decay=0.012)
            rng = np.random.default_rng(seed)
            best = 10.0
            curve = []
            for epoch in range(args.epochs):
                model.train()
                for ix in np.array_split(
                    rng.permutation(train), max(1, len(train) // 384)
                ):
                    model.zero_grad(set_to_none=True)
                    logits = model(*(a[ix] for a in arr))
                    loss = F.cross_entropy(logits, y[ix])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                    opt.step()
                if epoch in (8, 13):
                    opt.param_groups[0]["lr"] *= 0.55
                model.eval()
                with torch.no_grad():
                    post = torch.cat(
                        [
                            model(*(a[ix] for a in arr))
                            for ix in np.array_split(valid, 8)
                        ]
                    )
                    value = float(F.cross_entropy(post, y[valid]))
                curve.append(value)
                if value < best:
                    best = value
                    bestepoch = epoch + 1
                    weights = copy.deepcopy(
                        {k: v.detach().cpu() for k, v in model.state_dict().items()}
                    )
                if epoch + 1 - bestepoch >= 6 and epoch >= 12:
                    break
            info = dict(
                variant=tag,
                seed=seed,
                best_epoch=bestepoch,
                nll=best,
                curve=curve,
                parameters=sum(
                    p.numel() for p in model.parameters() if p.grad is not None
                ),
                device=str(dev),
            )
            torch.save(
                {
                    "weights": weights,
                    "config": [kind, dim, depth, drop, arr[1].shape[-1]],
                },
                file,
            )
            (out / (ident + ".json")).write_text(json.dumps(info, indent=2) + "\n")
            trials.append(info)
            print(ident, round(best, 5), bestepoch, flush=True)
            model.load_state_dict(weights)
            model.eval()
            with torch.no_grad():
                for name, indices in [("val", valid), ("test", test)]:
                    probs = torch.cat(
                        [
                            model(*(a[ix] for a in arr)).softmax(1)
                            for ix in np.array_split(indices, 10)
                        ]
                    )
                    np.save(out / (ident + "_" + name + ".npy"), probs.cpu().numpy())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    p.add_argument("--threads", default=2, type=int)
    p.add_argument("--epochs", default=18, type=int)
    p.add_argument("--seeds", nargs="+", default=[51], type=int)
    p.add_argument("--trials", nargs="+", required=True)
    fit(p.parse_args())
