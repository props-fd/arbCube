"""Two-ply graph of legal turns with shared estimators of mixed-pattern distances."""

import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path


class Policy(nn.Module):
    def __init__(self, kind="graph", width=48):
        super().__init__()
        self.kind = kind
        if kind == "shared":
            self.network = nn.Sequential(
                nn.Linear(7 * 20 + 6, 80),
                nn.LayerNorm(80),
                nn.SiLU(),
                nn.Linear(80, 80),
                nn.SiLU(),
                nn.Linear(80, 1),
            )
        else:
            self.embed = nn.Sequential(
                nn.Linear(20, width),
                nn.LayerNorm(width),
                nn.SiLU(),
                nn.Linear(width, width),
                nn.SiLU(),
            )
            self.residual = nn.Sequential(
                nn.Linear(width, 24), nn.SiLU(), nn.Linear(24, 1)
            )
            self.update = nn.Sequential(
                nn.Linear(3 * width + 3, width),
                nn.LayerNorm(width),
                nn.SiLU(),
                nn.Linear(width, width),
                nn.SiLU(),
                nn.Linear(width, 1),
            )
            self.blend = nn.Parameter(torch.tensor(0.0))
        self.register_buffer("id", torch.eye(6))

    def forward(self, x):
        x = x.float()
        legal = x[..., 0] < 250
        h = x.amax(-1)
        mean = x.mean(-1)
        z = torch.cat(
            ((x - h[..., None]) / 3, (h / 10)[..., None], (mean / 10)[..., None]), -1
        )
        z = z.masked_fill(~legal[..., None], 0.0)
        backed = torch.maximum(h[:, :, 0], h[:, :, 1:].amin(-1) + 1)
        prior = -1.8 * (backed + 0.15 * h[:, :, 0] + 0.1 * mean[:, :, 0])
        if self.kind == "shared":
            correction = self.network(
                torch.cat((z.flatten(2), self.id[None].expand(len(x), -1, -1)), -1)
            ).squeeze(-1)
            return (prior + correction).masked_fill(~legal[:, :, 0], -1000)
        emb = self.embed(z)
        v = h + F.softplus(self.residual(emb).squeeze(-1))
        leaf = emb[:, :, 1:]
        lv = v[:, :, 1:]
        mask = legal[:, :, 1:]
        root = emb[:, :, 0]
        if self.kind == "rewired":
            ids = (
                torch.arange(6, device=x.device)[:, None]
                + torch.tensor([1, 2, 3, 4, 5, 2], device=x.device)[None, :]
            ) % 6
            c = torch.arange(6, device=x.device)
            leaf = leaf[:, ids, c]
            lv = lv[:, ids, c]
            mask = mask[:, ids, c]
        w = F.softmax((-2.5 * lv).masked_fill(~mask, -1000), dim=2)
        wc = (leaf * w[..., None]).sum(2)
        mn = (lv * w).sum(2)
        summary = (leaf * mask[..., None]).sum(2) / mask.sum(2, keepdim=True).clamp_min(
            1
        )
        aux = torch.stack((v[:, :, 0] / 10, mn / 10, (v[:, :, 0] - mn) / 3), -1)
        learned = self.update(torch.cat((root, wc, summary, aux), -1)).squeeze(-1)
        score = (
            prior
            + learned
            - 2
            * torch.sigmoid(self.blend)
            * (torch.maximum(v[:, :, 0], mn + 1) - backed)
        )
        return score.masked_fill(~legal[:, :, 0], -1000)


def get_x(lib, board, grammar, base):
    from mixed import features

    x = features(lib, board, grammar)
    x[base[..., 0] == 255] = 255
    return np.concatenate((x, base), -1)


def init_policy(path, device="cpu"):
    from mixed import init

    lib, _ = init(size=2)
    ck = torch.load(Path(path), map_location="cpu", weights_only=True)
    net = Policy(ck["kind"], ck["width"]).to(device)
    net.load_state_dict(ck["state"])
    net.eval()

    def batch_score(board, grammar, base):
        x = torch.as_tensor(get_x(lib, board, grammar, base), device=device)
        with torch.inference_mode():
            return net(x).cpu().numpy()

    return batch_score
