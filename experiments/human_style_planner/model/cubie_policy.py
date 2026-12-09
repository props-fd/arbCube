"""A graph policy on the 12 edge pieces, eight corners and 24 possible pair slots.

A node observes its oriented sticker colors in the current center frame. Messages
from an edge and a corner meet at their potential CFOP pair. The location of
each pair is retained by the readout so outputs refer to the held cube.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from policy import SLOTS, NORMALS


def geometry(use_edges):
    positions = np.array([p for p, _ in SLOTS])
    locations = [p for p in sorted(set(map(tuple, positions))) if np.count_nonzero(p) >= 2]
    # Edges first, then corners. Repeating the final edge facelet is harmless
    # and allows one gathering operation for both node types.
    locations.sort(key=np.count_nonzero)
    groups = [np.flatnonzero((positions == p).all(1)).tolist() for p in locations]
    pieces = np.array([g + [g[-1]] * (3-len(g)) for g in groups])
    pairs = []
    corner_axes = []
    edge_axes = []
    for normal in NORMALS:
        for i, p in enumerate(locations):
            if i < 12 or np.dot(p, normal) != 1:
                continue
            j = locations.index(tuple(np.asarray(p) - normal))
            pairs.append([i, j])
            sides = [s // 9 for s in groups[j]]
            corner_axes.append([next(k for k, sticker in enumerate(groups[i]) if sticker//9 == side) for side in sides])
            edge_axes.append([0, 1])
    pairs = np.asarray(pairs)
    if not use_edges:
        # Every edge is relabeled globally, preserving all node degrees. Disallow
        # an actual physical neighbor for each of the three incident corners.
        # First all-nonneighbor bijection from NumPy RNG seed 31604.
        perm = np.array([6,11,8,9,10,7,4,1,2,3,0,5])
        pairs[:, 1] = perm[pairs[:, 1]]
    return pieces, pairs, np.asarray(corner_axes), np.asarray(edge_axes)


class CubiePolicy(nn.Module):
    def __init__(self, use_edges=True, width=24):
        super().__init__()
        self.config = dict(family="cubie", use_edges=use_edges, width=width)
        groups, pairs, corner_axes, edge_axes = geometry(use_edges)
        for name, value in [('groups', groups), ('pairs', pairs), ('corner_axes', corner_axes), ('edge_axes', edge_axes)]:
            self.register_buffer(name, torch.tensor(value, dtype=torch.long))
        self.register_buffer('goal_faces', self.groups//9)
        self.register_buffer('prior', torch.zeros(28, 28, 27))
        self.token = nn.Embedding(216, width)
        self.slot = nn.Parameter(torch.empty(20, width))
        nn.init.normal_(self.slot, std=.15)
        self.node_input = nn.Linear(width + 3*6 + 3, width)
        # Shared pair update, followed by return messages pooled into piece nodes.
        self.edge_message = nn.Linear(2*width+4, width)
        self.register_buffer('incidence', F.one_hot(self.pairs,20).sum(1).T.float())
        self.update = nn.Linear(width, width, bias=False)
        self.readout = nn.Sequential(
            nn.Linear((20+24)*width + 36 + 56, 256), nn.LayerNorm(256), nn.SiLU(),
            nn.Dropout(.08), nn.Linear(256, 160), nn.LayerNorm(160), nn.SiLU())
        self.move = nn.Linear(160, 27)
        self.stage = nn.Linear(160, 7)
        self.remaining = nn.Linear(160, 1)

    def encode(self, states):
        states = states.long()
        centers = states[:,4::9]
        relative = centers.argsort(1).gather(1,states)
        return relative[:, self.groups], centers

    def encoded(self, colors, centers, history):
        colors = colors.long()
        match = colors == self.goal_faces
        code = (colors[:,:,0]*6 + colors[:,:,1])*6 + colors[:,:,2]
        node = self.token(code) + self.slot
        node = F.silu(self.node_input(torch.cat((node, F.one_hot(colors,6).flatten(2).float(), match.float()), -1)))
        c, e = self.pairs.T
        # Compare the two side stickers touching across the prospective pair.
        corner = colors[:,c].gather(2,self.corner_axes.expand(len(colors),-1,-1))
        edge = colors[:,e].gather(2,self.edge_axes.expand(len(colors),-1,-1))
        quality = torch.cat(((edge == corner),match[:,c].all(-1,keepdim=True),match[:,e].all(-1,keepdim=True)), -1).float()
        pair = F.silu(self.edge_message(torch.cat((node[:,c], node[:,e], quality), -1)))
        agg = (self.incidence / self.incidence.sum(1,keepdim=True)) @ pair
        node = node + F.silu(self.update(agg))
        z = self.readout(torch.cat((node.flatten(1),pair.flatten(1), F.one_hot(centers.long(),6).flatten(1),
                                    F.one_hot(history.long(),28).flatten(1)),1))
        return self.move(z) + self.prior[history[:,0],history[:,1]], self.stage(z), self.remaining(z).squeeze(-1)*30

    def forward(self, states, history=None):
        if history is None:
            history = torch.full((len(states),2),27,dtype=torch.long,device=states.device)
        colors, centers = self.encode(states)
        return self.encoded(colors, centers, history)


class CubieEnsemble(nn.Module):
    """Validation-weighted action/stage probabilities and remaining-work estimates."""
    def __init__(self, use_edges=True, width=24, fraction=.5):
        super().__init__()
        self.config = dict(family='cubie_ensemble', use_edges=use_edges, width=width, fraction=fraction)
        self.members = nn.ModuleList([CubiePolicy(use_edges,width) for _ in range(2)])
        self.fraction = fraction

    def forward(self, states, history=None):
        first,second = [m(states,history) for m in self.members]
        mixtures=[]
        for index in (0,1):
            p = first[index].softmax(1)*(1-self.fraction) + second[index].softmax(1)*self.fraction
            mixtures.append(p.clamp_min(1e-30).log())
        return *mixtures, first[2]*(1-self.fraction) + second[2]*self.fraction
