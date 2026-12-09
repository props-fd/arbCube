"""Share value estimates and messages across the actual children of each candidate turn."""
import itertools
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def linear(in_size, hidden, out):
    return nn.Sequential(nn.Linear(in_size, hidden), nn.SiLU(), nn.Linear(hidden, out))


class Ranker(nn.Module):
    def __init__(self, kind, width):
        super().__init__()
        self.kind = kind
        self.width = width
        if kind == "flat":
            self.flat = nn.Sequential(nn.Linear(18*16*15, 160), nn.LayerNorm(160),
                                      nn.SiLU(), nn.Linear(160, 96), nn.SiLU(), nn.Linear(96, 18))
        elif kind in ("shared", "sorted"):
            self.head = nn.Sequential(nn.Linear(16*15, 3*width), nn.LayerNorm(3*width),
                                      nn.SiLU(), nn.Linear(3*width, 2*width), nn.SiLU(), nn.Linear(2*width,1))
        else:
            self.encode = linear(15, width, width)
            self.update = linear(4*width+3, 2*width, 1)
            self.value = linear(width, width, 1)
            self.register_buffer("shuffle", torch.tensor(np.random.default_rng(3011).permutation(270)))
            # The tree and hierarchical perceptron both reuse parameters over the successor sets.
            if kind == "attention":
                self.attention = linear(2*width, width, 1)
            if kind == "overlap":
                subsets = list(itertools.combinations(range(6), 4))
                incidence = np.array([[int(k in p) for k in range(6)] for p in subsets])
                self.register_buffer("subsets", torch.tensor(incidence,dtype=torch.float))
                self.factor = linear(3, 12, 8)
                self.back = linear(16, 16, 1)

    def forward(self, x):
        x = x.float()
        b = x.amax(-1)
        first = b[:, :, 0]
        next_b = b[:, :, 1:]
        bound = torch.maximum(first, 1 + next_b.amin(-1))
        # A candidate already at the goal has distance zero.
        bound = torch.where(first == 0, 0, bound)
        scaled = (x - 5) / 2
        if self.kind == "flat":
            q = bound + self.flat(scaled.flatten(1))
        elif self.kind in ("shared", "sorted"):
            if self.kind == "sorted":
                leaf = scaled[:, :, 1:]
                rank = leaf.amax(-1) + 0.2 * leaf.mean(-1)
                ix = rank.argsort(dim=2, stable=True)
                leaf = torch.gather(leaf, 2, ix[..., None].expand_as(leaf))
                scaled = torch.cat([scaled[:, :, :1], leaf], 2)
            q = bound + self.head(scaled.flatten(2)).squeeze(-1)
        else:
            h = self.encode(scaled)
            own, kids = h[:, :, 0], h[:, :, 1:]
            if self.kind == "rewired":
                kids = kids.flatten(1,2)[:, self.shuffle].reshape_as(kids)
            leaf_value = next_b + self.value(kids).squeeze(-1)
            if self.kind == "attention":
                weighted = torch.sum(kids * self.attention(torch.cat([
                    own[:,:,None].expand_as(kids), kids],-1)).softmax(2), dim=2)
            else:
                weighted = torch.sum(kids * (-3*leaf_value).softmax(2)[...,None], dim=2)
            summary = torch.stack([bound-5, leaf_value.amin(2)-5, leaf_value.mean(2)-6], -1)
            delta = self.update(torch.cat([own,kids.mean(2),kids.amax(2),weighted,summary],-1)).squeeze(-1)
            if self.kind == "overlap":
                root = scaled[:,:,0]
                f = self.factor(torch.stack([root, scaled[:,:,1:].amin(2),
                                              scaled[:,:,1:].mean(2)], -1))
                pieces = self.subsets.T @ f / 10
                updated = torch.cat([f, self.subsets @ pieces / 4], -1)
                delta = delta + self.back(updated).squeeze(-1).mean(-1)
            q = bound + delta
        return q
