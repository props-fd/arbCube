"""Fit next-move scores for optimal extended-cross search on solver-labelled states."""

import argparse
import itertools
import json
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from torch import nn
from engine import HERE

GROUPS = list(itertools.combinations(range(6), 4))


def overlap():
    a = np.array(
        [[len(set(i) & set(j)) == 3 for i in GROUPS] for j in GROUPS], np.float32
    )
    return a / a.sum(axis=1, keepdims=True)


def base_score(x):
    moves = x[:, :18]
    return -2.5 * moves.amax(-1) - 1.5 * moves.mean(-1)


def inputs(x):
    moves = x[:, :18]
    parent = x[:, 18:].expand_as(moves)
    return torch.stack([(moves - 5) / 2, (parent - 5) / 2, moves - parent], dim=-1)


class Model(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == "flat_mlp":
            self.net = nn.Sequential(
                nn.Linear(19 * 15, 192),
                nn.LayerNorm(192),
                nn.GELU(),
                nn.Linear(192, 128),
                nn.GELU(),
                nn.Linear(128, 18),
            )
        elif kind == "shared_mlp":
            self.net = nn.Sequential(
                nn.Linear(45, 72),
                nn.LayerNorm(72),
                nn.GELU(),
                nn.Linear(72, 72),
                nn.GELU(),
                nn.Linear(72, 1),
            )
        else:
            adj = overlap()
            if kind.startswith("typed"):
                adj = []
                for add, drop in itertools.product([False, True], repeat=2):
                    mask = np.zeros((15, 15), np.float32)
                    for i, g in enumerate(GROUPS):
                        for j, k in enumerate(GROUPS):
                            plus = set(k) - set(g)
                            minus = set(g) - set(k)
                            if (
                                len(plus) == len(minus) == 1
                                and (5 in plus) == add
                                and (5 in minus) == drop
                            ):
                                mask[i, j] = 1
                    mask /= mask.sum(1, keepdims=True).clip(1)
                    adj.append(mask)
                adj = np.stack(adj)
            if kind in ("rewired", "typed_rewired"):
                perm = np.random.default_rng(76).permutation(15)
                adj = adj[..., perm, :][..., :, perm]
            self.register_buffer("adj", torch.tensor(adj))
            self.register_buffer("ident", torch.eye(15))
            self.enc = nn.Linear(18, 12)
            self.message = nn.Sequential(
                nn.Linear(60 if kind.startswith("typed") else 24, 16),
                nn.GELU(),
                nn.Linear(16, 12),
            )
            self.out = nn.Sequential(nn.Linear(36, 32), nn.GELU(), nn.Linear(32, 1))

    def forward(self, x):
        prior = base_score(x)
        if self.kind == "flat_mlp":
            return prior + self.net(((x - 5) / 2).flatten(1))
        h = inputs(x)
        if self.kind == "shared_mlp":
            return prior + self.net(h.flatten(2)).squeeze(-1)
        node = torch.nn.functional.gelu(
            self.enc(torch.cat([h, self.ident.expand(*h.shape[:2], 15, 15)], dim=-1))
        )
        if self.kind.startswith("typed"):
            nei = torch.cat([torch.matmul(a, node) for a in self.adj], -1)
        else:
            nei = torch.matmul(self.adj, node)
        node = node + self.message(torch.cat([node, nei], dim=-1))
        combined = torch.cat([node.mean(-2), node.amax(-2), node.amin(-2)], dim=-1)
        return prior + self.out(combined).squeeze(-1)


def correct(logits, y):
    chosen = logits.argmax(1)
    return float(y[torch.arange(len(y), device=y.device), chosen].float().mean())


def summaries(logits, y, dist):
    logp = logits.log_softmax(-1)
    target = y / y.sum(1, keepdim=True).clamp_min(1)
    return {
        "optimal": correct(logits, y),
        "ce": float(-(target * logp).sum(1).mean()),
        "depth8plus": correct(logits[dist >= 8], y[dist >= 8]),
    }


def scores(model, x, batch=128):
    with torch.no_grad():
        return torch.cat([model(q) for q in x.split(batch)])


def load(cache, split, device):
    raw = np.load(cache / f"{split}.npz")
    keep = raw["d"] > 0
    return tuple(
        torch.tensor(raw[k][keep], device=device, dtype=torch.float32)
        for k in ["x", "y", "d"]
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", default=HERE / "results", type=Path)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--seed", type=int, default=155)
    p.add_argument("--device", default="cpu")
    p.add_argument(
        "--models", nargs="+", default=["flat_mlp", "shared_mlp", "graph", "rewired"]
    )
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    tx, ty, td = load(a.cache, "train", a.device)
    vx, vy, vd = load(a.cache, "validation", a.device)
    ox, oy, od = load(a.cache, "official", a.device)
    for kind in a.models:
        torch.manual_seed(a.seed)
        net = Model(kind).to(a.device)
        opt = torch.optim.AdamW(net.parameters(), lr=0.002)
        best = 1e10
        logs = []
        start = monotonic()
        for epoch in range(a.epochs):
            net.train()
            lr = 0.0004 + 0.0016 * (1 + np.cos(epoch / a.epochs * np.pi)) / 2
            for group in opt.param_groups:
                group["lr"] = lr
            for ind in torch.randperm(len(tx), device=a.device).split(a.batch):
                z = net(tx[ind])
                target = ty[ind]
                target = target / target.sum(1, keepdim=True)
                loss = -(target * z.log_softmax(1)).sum(1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            net.eval()
            dev = summaries(scores(net, vx), vy, vd)
            logs.append(dev)
            if dev["ce"] < best:
                best = dev["ce"]
                torch.save(
                    {"kind": kind, "state": net.state_dict(), "epoch": epoch + 1},
                    a.out / f"{kind}.pt",
                )
            print(kind, epoch + 1, dev, round(monotonic() - start, 1), flush=True)
        ck = torch.load(a.out / f"{kind}.pt", map_location=a.device, weights_only=True)
        net.load_state_dict(ck["state"])
        net.eval()
        row = {
            "model": kind,
            "parameters": sum(q.numel() for q in net.parameters()),
            "device": str(next(net.parameters()).device),
            "train": len(tx),
            "validation": len(vx),
            "official": len(ox),
            "epochs": logs,
            "updates": a.epochs * ((len(tx) + a.batch - 1) // a.batch),
            "validation_selected_epoch": ck["epoch"],
            "seed": a.seed,
            "official_metrics": summaries(scores(net, ox), oy, od),
        }
        (a.out / f"{kind}_fit.json").write_text(json.dumps(row, indent=2) + "\n")


if __name__ == "__main__":
    main()
