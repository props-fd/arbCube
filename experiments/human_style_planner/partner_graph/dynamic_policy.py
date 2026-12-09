"""Predict human turns with messages along the color partners for each unsolved board."""
from pathlib import Path
import sys
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

BASE = "cubie_graph"


class PieceEncoder:
    """Gather each piece at its observed location, indexed by its solved color identity."""
    def __init__(self, root):
        sys.path.insert(0, str(Path(root).resolve() / "model"))
        from cubie_policy import geometry
        from policy import SLOTS
        self.groups, self.pairs, _, _ = geometry(True)
        self.false_pairs = geometry(False)[1]
        self.coords = np.array([SLOTS[slots[0]][0] for slots in self.groups])
        # Six-bit set of the two edge colors or three corner colors identifies a piece.
        home_colors = self.groups // 9
        masks = np.bitwise_or.reduce(1 << home_colors, axis=1)
        self.id_by_mask = np.full(64, -1, dtype=np.int64)
        self.id_by_mask[masks] = np.arange(20)
        assert len(set(masks)) == 20
        assert not set(map(tuple, self.pairs)) & set(map(tuple, self.false_pairs))
        assert np.array_equal(np.sort(self.pairs, axis=0), np.sort(self.false_pairs, axis=0))

    def parts(self, states):
        data = np.asarray(states)
        centers = data[:, 4::9]
        pieces = np.take_along_axis(centers.argsort(1), data, axis=1)[:, self.groups]
        ids = self.id_by_mask[np.bitwise_or.reduce(1 << pieces, axis=2)]
        # Assert a bijection before inversion. A corrupted board should never silently wrap.
        if not np.all(np.sort(ids, axis=1) == np.arange(20)):
            raise ValueError("Board must contain each edge and corner exactly once")
        current = np.argsort(ids, axis=1)
        colors = np.take_along_axis(pieces, current[:, :, None], axis=1)
        color_ids = colors[:,:,0]*36 + colors[:,:,1]*6 + colors[:,:,2]
        return current.astype("uint8"), color_ids.astype("uint8")


class PartnerMessages(nn.Module):
    def __init__(self, geometry, rewired=False):
        super().__init__()
        self.register_buffer("links", torch.from_numpy(geometry.false_pairs if rewired else geometry.pairs))
        self.register_buffer("coords", torch.as_tensor(geometry.coords, dtype=torch.float32))
        self.colors = nn.Embedding(216, 12)
        self.slot = nn.Embedding(20, 12)
        self.home = nn.Parameter(torch.empty(20, 12))
        nn.init.normal_(self.home, std=.1)
        self.message = nn.Sequential(nn.Linear(3*12*2+3,24), nn.SiLU(), nn.Linear(24,16), nn.SiLU())
        self.history = nn.Embedding(28,12)
        self.stage_readout = nn.Sequential(nn.Linear(24*16 + 2*12 + 7, 96), nn.LayerNorm(96),
                                         nn.SiLU(), nn.Dropout(.15), nn.Linear(96,27))
        # Zero residual exactly reproduces the frozen graph before learning.
        nn.init.zeros_(self.stage_readout[-1].weight)
        nn.init.zeros_(self.stage_readout[-1].bias)

    def forward(self, current, color_ids, history, stage):
        loc = current.long()
        nodes = torch.cat((self.colors(color_ids.long()),self.slot(loc),
                           self.home.expand(len(loc), -1, -1)), dim=2)
        corners, edges = self.links.T
        relative = self.coords[loc[:,edges]] - self.coords[loc[:,corners]]
        msg = self.message(torch.cat((nodes[:,corners], nodes[:,edges], relative), dim=2))
        return self.stage_readout(torch.cat((msg.flatten(1), self.history(history.long()).flatten(1), stage), dim=1))


class DynamicPolicy:
    """Return N×27 normalized log-probabilities. Only preceding, chronological turns enter."""
    def __init__(self, root, asset_dir, arm="physical"):
        if arm not in ("physical","false_partners","original"):
            raise ValueError(arm)
        self.geometry = PieceEncoder(root)
        from history_policy import open_history_policy
        self.base = open_history_policy(Path(root)/"model/checkpoints"/(BASE+".pt"))
        self.branch = None
        if arm != "original":
            self.branch = PartnerMessages(self.geometry, rewired=arm=="false_partners")
            self.branch.load_state_dict(torch.load(Path(asset_dir)/(arm+".pt"), map_location="cpu", weights_only=True))
            self.branch.eval()

    @torch.inference_mode()
    def predict(self, states, history):
        states, history = np.asarray(states), np.asarray(history)
        if states.shape != (len(states),54) or history.ndim != 2 or len(history)!=len(states):
            raise ValueError("Expected N by 54 states and N input histories.")
        h = np.pad(history[:,-2:],((0,0),(max(0,2-history.shape[1]),0)),constant_values=27)
        output = []
        for lo in range(0,len(states),512):
            board = states[lo:lo+512]
            past = torch.as_tensor(h[lo:lo+512],dtype=torch.long)
            logits,stage,_ = self.base(torch.as_tensor(board),past)
            if self.branch is not None:
                cur,col = self.geometry.parts(board)
                logits = logits + self.branch(torch.from_numpy(cur),torch.from_numpy(col),past,stage.softmax(1))
            output.append(logits.log_softmax(1).numpy())
        return np.concatenate(output) if output else np.empty((0,27),dtype=np.float32)
