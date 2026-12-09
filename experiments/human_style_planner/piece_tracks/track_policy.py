"""Causal piece tracks over four preceding recorded turns for next-action prediction."""
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

LAGS = 4
ACTIONS = 27
MISSING = 60


class PieceTracks:
    """Index by permanent color identity to follow a piece even through whole-cube rotations."""
    def __init__(self, root):
        root = Path(root).resolve()
        sys.path[:0] = [str(root), str(root / "model")]
        from data.cube_graph import PERMS
        from cubie_policy import geometry
        self.groups, self.pairs, _, _ = geometry(True)
        homes = self.groups // 9
        self.identities = np.full(64, -1, np.int16)
        mask = np.bitwise_or.reduce(1 << homes, axis=1)
        self.identities[mask] = np.arange(20)
        self.inverse = np.concatenate([np.argsort(PERMS, axis=1), np.arange(54)[None, :]])
        self.forward = PERMS
        assert len(set(mask)) == 20

    def pose(self, states):
        colors = np.asarray(states, dtype=np.int16)[:, self.groups]
        seen = self.identities[np.bitwise_or.reduce(1 << colors, axis=2)]
        if not np.all(np.sort(seen, axis=1) == np.arange(20)):
            raise ValueError("Expected a complete legal set of color identities.")
        sites = np.argsort(seen, axis=1)
        orientation = np.take_along_axis(colors.argmin(2), sites, axis=1)
        return (3 * sites + orientation).astype(np.uint8)

    def encode(self, states, history):
        h = np.asarray(history)
        s = np.asarray(states)
        if h.ndim != 2 or s.shape != (len(h),54):
            raise ValueError("Expected N boards with chronological per-board histories.")
        h = np.pad(h[:, -LAGS:], ((0, 0), (max(0,LAGS-h.shape[1]),0)),
                   constant_values=ACTIONS).astype(np.int64)
        tracks = np.full((len(s), 20, LAGS+1), MISSING, dtype=np.uint8)
        tracks[:,:,0] = self.pose(s)
        for lag in range(1,LAGS+1):
            action = h[:,-lag]
            s = np.take_along_axis(s, self.inverse[action], axis=1)
            observed = action != ACTIONS
            tracks[observed,:,lag] = self.pose(s[observed])
        return tracks


class TrackNetwork(nn.Module):
    """The history of each piece passes through a shared temporal and corner-edge message."""
    def __init__(self, pairs, rewired=False):
        super().__init__()
        # All nodes receive exactly one temporal track. The altered linkage is an edge-
        # and corner-preserving derangement, shared across all boards and all four lags.
        perm = np.r_[np.roll(np.arange(12),3),12+np.roll(np.arange(8),3)] if rewired else np.arange(20)
        self.register_buffer("prior_nodes", torch.tensor(perm))
        self.register_buffer("pairs", torch.as_tensor(pairs))
        self.register_buffer("codebook", torch.eye(MISSING+1))
        self.register_buffer("movebook", torch.eye(ACTIONS+1))
        self.register_buffer("palette", torch.eye(6))
        self.identity = nn.Parameter(torch.empty(20, 12))
        nn.init.normal_(self.identity, std=.15)
        self.pose = nn.Linear(MISSING+1,18)
        self.temporal = nn.Sequential(nn.Linear(18*(LAGS+1)+12,52),nn.LayerNorm(52),nn.SiLU(),
                                      nn.Linear(52,32),nn.SiLU())
        self.pair_msg = nn.Sequential(nn.Linear(2*32,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU())
        self.readout = nn.Sequential(nn.Linear(20*32 + 24*16 + 4*28 + 6*6,320),nn.LayerNorm(320),
                                     nn.SiLU(),nn.Dropout(.12),nn.Linear(320,160),nn.LayerNorm(160),
                                     nn.SiLU())
        self.next_move = nn.Linear(160,27)
        self.stage = nn.Linear(160,7)

    def forward(self, tracks, h, centers, short_prior):
        x = self.pose(self.codebook[tracks.long()])
        past = x[:,self.prior_nodes,1:].flatten(2)
        node = self.temporal(torch.cat((x[:,:,0],past,self.identity.expand(len(x),-1,-1)), dim=2))
        # Restore held-frame spatial order, so neighboring corner-edge sites interact.
        order = (tracks[:,:,0].int() // 3).argsort(1)
        sites = torch.gather(node, 1, order[:,:,None].expand(-1,-1,node.shape[-1]))
        left, right = self.pairs.T
        pair = self.pair_msg(torch.cat((sites[:,left], sites[:,right]),dim=2))
        z = self.readout(torch.cat((node.flatten(1), pair.flatten(1),
                                    self.movebook[h.long()].flatten(1),self.palette[centers.long()].flatten(1)),dim=1))
        return self.next_move(z)+short_prior, self.stage(z)


class TrackPolicy:
    def __init__(self, root, weights_dir, arm="physical"):
        import json
        root, wd = Path(root).resolve(), Path(weights_dir)
        sys.path.insert(0,str(root/"temporal_policy"))
        from context_policy import ContextPolicy
        self.base = ContextPolicy(root,root/"temporal_policy/results","physical")
        if arm not in ("physical","rewired","original"):
            raise ValueError(arm)
        self.arm = arm
        self.geometry = PieceTracks(root)
        self.prior = np.load(root/"model/checkpoints/boosted_prior.npy")
        if arm != "original":
            self.net = TrackNetwork(self.geometry.pairs,rewired=arm=="rewired")
            self.net.load_state_dict(torch.load(wd/(arm+".pt"),map_location="cpu",weights_only=True))
            self.net.eval()
            self.weight = json.loads((wd/"settings.json").read_text())[arm]["weight"]

    @torch.inference_mode()
    def predict(self, states, history):
        from context_policy import prepare
        states = np.asarray(states)
        h = prepare(history,len(states))
        baseline = self.base.predict(states,h)
        if self.arm == "original" or not len(states):
            return baseline
        rows = []
        for lo in range(0,len(states),384):
            s, v = states[lo:lo+384],h[lo:lo+384]
            tr = torch.from_numpy(self.geometry.encode(s,v))
            logits,_ = self.net(tr,torch.from_numpy(v[:,-LAGS:]),torch.as_tensor(s[:,4::9]),
                                torch.as_tensor(self.prior[v[:,-2],v[:,-1]]))
            p = logits.softmax(1)*self.weight + torch.from_numpy(baseline[lo:lo+len(s)]).exp()*(1-self.weight)
            rows.append(p.clamp_min(1e-30).log().numpy())
        return np.concatenate(rows)

    def close(self):
        self.base.close()

