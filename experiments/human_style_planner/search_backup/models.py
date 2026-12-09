"""Rank first moves by passing values from the legal continuation tree to its roots."""

import torch
from torch import nn


# Every node sees the same scalar observations, independently of the candidate move identity.
def scaled(x):
    center = torch.tensor(
        [5, 5, 0, 0, 6, 5, 5, 0, 0, 6, 5, 5, 5, 6, 5, 5, 5, 5],
        device=x.device,
        dtype=x.dtype,
    )
    return (x - center[: x.shape[-1]]) * 0.7


def floor_score(x):
    # Ties are refined by continuation statistics. Terminal states take precedence.
    terminal = (x[:, :, 0, 0] == 0).float() * 35
    v = x[:, :, 0, 4]
    if x.shape[-1] >= 10:
        v = 0.35 * v + 0.65 * x[:, :, :, 9].amin(2)
        terminal = terminal + (x[:, :, :, 5] == 0).any(2) * 18
    if x.shape[-1] == 18:
        v = 0.20 * v + 0.80 * x[:, :, :, 10].amin(2)
        terminal = terminal + (x[:, :, :, 14] == 0).any(2) * 8
    return -4 * v + terminal


class TreePolicy(nn.Module):
    def __init__(self, kind, width, depth):
        super().__init__()
        self.kind = kind
        self.depth = depth
        self.width = width
        d = {1: 5, 2: 10, 3: 18}[depth]
        if kind == "flat":
            self.wide = nn.Sequential(
                nn.Linear(18 * 15 * d, 96),
                nn.LayerNorm(96),
                nn.SiLU(),
                nn.Linear(96, 96),
                nn.SiLU(),
                nn.Linear(96, 18),
            )
        elif kind in ("shared", "sorted_shared"):
            self.wide = nn.Sequential(
                nn.Linear(15 * d, width * 2),
                nn.LayerNorm(width * 2),
                nn.SiLU(),
                nn.Linear(width * 2, width * 2),
                nn.SiLU(),
                nn.Linear(width * 2, 1),
            )
        else:
            self.leaf = nn.Sequential(
                nn.Linear(d, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU()
            )
            self.head = nn.Sequential(
                nn.Linear(width * (5 if kind == "order_tree" else 3) + 5, width),
                nn.SiLU(),
                nn.Linear(width, 1),
            )
            self.temperature = nn.Parameter(torch.zeros(width))
            if kind == "rewired":
                permutation = torch.randperm(
                    18 * 15, generator=torch.Generator().manual_seed(62043)
                )
                self.register_buffer("perm", permutation)
        self.d = d

    def forward(self, raw):
        raw = raw[..., : self.d].float()
        prior = floor_score(raw)
        x = scaled(raw)
        if self.kind == "flat":
            z = self.wide(x.flatten(1))
        elif self.kind in ("shared", "sorted_shared"):
            if self.kind == "sorted_shared":
                k = (
                    raw[..., 10]
                    if self.depth == 3
                    else raw[..., 9]
                    if self.depth == 2
                    else raw[..., 4]
                )
                order = torch.argsort(k, dim=2, stable=True)
                x = x.gather(2, order.unsqueeze(-1).expand_as(x))
            z = self.wide(x.flatten(2)).squeeze(-1)
        else:
            h = self.leaf(x)
            if self.kind == "rewired":
                h = h.flatten(1, 2)[:, self.perm].reshape_as(h)
            peak = h.amax(2)
            mean = h.mean(2)
            tau = self.temperature.exp().clamp(0.2, 5)
            soft = torch.logsumexp(h * tau, dim=2) / tau - 2.7080502 / tau
            if self.kind == "order_tree":
                # Quantile messages encode how many near-optimal continuations support a choice.
                high = h.topk(4, dim=2).values
                pooled = [mean, peak, soft, high[:, :, 1], high[:, :, 3]]
            else:
                pooled = [mean, peak, soft]
            z = self.head(torch.cat([*pooled, x[:, :, 0, :5]], -1)).squeeze(-1)
        return z + prior


def classical_features(x):
    # Same observations and the same 18 x 15 legal second moves. Shared hand-designed aggregation.
    x = x.float()
    f = [x[:, :, 0, j] for j in range(5)]
    for j in range(5, x.shape[-1]):
        v = x[:, :, :, j]
        f.extend([v.amin(2), -torch.logsumexp(-3 * v, dim=2) / 3, v.mean(2)])
    return torch.stack([*f, floor_score(x)], -1)
