"""Shared child-state energies are passed along legal transitions to score root moves."""

import torch
from torch import nn
from torch.nn import functional as F


class DepthNetwork(nn.Module):
    def __init__(self, kind="graph", width=64):
        super().__init__()
        self.kind = kind
        if kind == "shared":
            # Equal data and two-hop legal futures for all candidates; capacity is at
            # least the graph's at width 64. It has the same distance-class supervision.
            self.enc = nn.Sequential(
                nn.Linear(7 * 36, 112),
                nn.LayerNorm(112),
                nn.SiLU(),
                nn.Linear(112, 112),
                nn.SiLU(),
            )
            dim = 112
        else:
            self.enc = nn.Sequential(
                nn.Linear(36, width),
                nn.LayerNorm(width),
                nn.SiLU(),
                nn.Linear(width, width),
                nn.SiLU(),
            )
            self.value = nn.Sequential(
                nn.Linear(width, width // 2), nn.SiLU(), nn.Linear(width // 2, 1)
            )
            self.combine = nn.Sequential(
                nn.Linear(width * 3 + 2, width * 2),
                nn.LayerNorm(width * 2),
                nn.SiLU(),
                nn.Linear(width * 2, width),
                nn.SiLU(),
            )
            dim = width
        self.action = nn.Linear(dim, 1)
        self.distance = nn.Linear(dim, 32)

    def forward(self, data):
        x = data.float()
        mask = x[..., 0] != 255
        if x.shape[-1] != 34:
            raise ValueError(
                "Expected 16 pattern maxima, 16 sums and 2 component distances"
            )
        feat = torch.cat((x[..., :16], x[..., 16:32] * 0.25, x[..., 32:]), -1)
        h = feat.amax(-1)
        mean = torch.cat((feat[..., 16:32], feat[..., 32:]), -1).mean(-1)
        z = torch.cat(
            ((feat - h[..., None]) * 0.3, (h / 10)[..., None], (mean / 10)[..., None]),
            -1,
        ).masked_fill(~mask[..., None], 0)
        heur = (h + 0.1 * mean).masked_fill(~mask, 1000)
        base = -2.0 * torch.maximum(heur[:, :, 0], heur[:, :, 1:].amin(2) + 1.5)
        if self.kind == "shared":
            output = self.enc(z.flatten(2))
        else:
            emb = self.enc(z)
            parent = emb[:, :, 0]
            children = emb[:, :, 1:]
            valid = mask[:, :, 1:]
            mv = heur[:, :, 1:] + self.value(children).squeeze(-1)
            if self.kind == "rewired":
                ar = torch.arange(6, device=x.device)
                shift = torch.tensor([1, 2, 3, 4, 5, 2], device=x.device)
                p = (ar[:, None] + shift[None, :]) % 6
                children = children[:, p, ar]
                valid = valid[:, p, ar]
                mv = mv[:, p, ar]
            w = F.softmax((-2 * mv).masked_fill(~valid, -1000), dim=-1)
            soft = (w[..., None] * children).sum(2)
            avg = (children * valid[..., None]).sum(2) / valid.sum(
                2, keepdim=True
            ).clamp_min(1)
            exp = (mv * w).sum(2)
            output = self.combine(
                torch.cat(
                    (
                        parent,
                        soft,
                        avg,
                        (exp / 10)[..., None],
                        ((exp - heur[:, :, 0]) / 3)[..., None],
                    ),
                    -1,
                )
            )
        logits = (base + self.action(output).squeeze(-1)).masked_fill(
            ~mask[:, :, 0], -1000
        )
        return logits, self.distance(output)
