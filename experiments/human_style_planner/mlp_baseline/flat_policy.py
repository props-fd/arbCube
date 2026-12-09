"""A dense multilayer perceptron using all physical graph input observations."""
import numpy as np
import torch
from torch import nn


def encode(states, geometry):
    groups, pairs, ca, ea = geometry(True)
    corners, edges = pairs.T
    parts = []
    for lo in range(0,len(states),4096):
        state = states[lo:lo+4096]
        centers = state[:,4::9]
        relative = np.take_along_axis(centers.argsort(1), state, axis=1)
        colors = relative[:,groups]
        matches = colors == groups//9
        codes = (colors[:,:,0]*6+colors[:,:,1])*6+colors[:,:,2]
        aligned = np.take_along_axis(colors[:,corners],ca[None,:,:],2) == np.take_along_axis(colors[:,edges],ea[None,:,:],2)
        quality = np.concatenate([aligned,matches[:,corners].all(2,keepdims=True),
                                  matches[:,edges].all(2,keepdims=True)],axis=2)
        parts.append(tuple(a.astype(np.uint8) for a in
                           (codes,colors.reshape(len(state),-1),matches.reshape(len(state),-1),
                            quality.reshape(len(state),-1),centers)))
    return tuple(np.concatenate(block) for block in zip(*parts))


class FlatPieceMLP(nn.Module):
    """Piece code lookup followed by ordinary, fully connected layers on flattened slots."""
    def __init__(self, width=271):
        super().__init__()
        self.width = width
        self.piece = nn.Embedding(216,24)
        self.register_buffer('palette',torch.eye(6))
        self.register_buffer('actions',torch.eye(28))
        self.register_buffer('prior',torch.zeros(28,28,27))
        self.readout = nn.Sequential(nn.Linear(20*24+60*6+60+24*4+6*6+2*28,width),
                                     nn.LayerNorm(width),nn.SiLU(),nn.Dropout(.08),
                                     nn.Linear(width,160),nn.LayerNorm(160),nn.SiLU())
        self.move = nn.Linear(160,27)
        self.stage = nn.Linear(160,7)
        self.remaining = nn.Linear(160,1)

    def features(self, codes, colors, match, pair, centers, hist):
        return self.readout(torch.cat((self.piece(codes.long()).flatten(1),self.palette[colors.long()].flatten(1),
            match.float(),pair.float(),self.palette[centers.long()].flatten(1),self.actions[hist.long()].flatten(1)),1))

    def forward(self, codes, colors, match, pair, centers, hist):
        z = self.features(codes,colors,match,pair,centers,hist)
        return self.move(z)+self.prior[hist[:,0].long(),hist[:,1].long()],self.stage(z),self.remaining(z).squeeze(1)*30
