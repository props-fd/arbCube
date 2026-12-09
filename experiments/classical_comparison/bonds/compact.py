"""Fit and deploy finite learned contact messages directly in the native aggregation loop."""

import argparse
import ctypes
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from train import engine, key, sample_data, HERE, ROOT
from pose import FrameGraph
from fast import FastFrame
from timed import Search


class Compact(nn.Module):
    def __init__(self, channels, context):
        super().__init__()
        self.context = context
        self.layer = nn.Linear(225 if context else 75, channels, bias=False)
        self.head = (
            nn.Identity() if channels == 1 else nn.Sequential(nn.SiLU(), nn.Linear(channels, 1))
        )

    def forward(self, x):
        if not self.context:
            x = x.reshape(*x.shape[:-1], 75, 3).sum(-1)
        return self.head(self.layer(x)).squeeze(-1)


def fit(root):
    Cube = engine(root)
    torch.set_num_threads(1)
    losses = {}
    for d in (3, 4):
        c = Cube("3" * d)
        native = FastFrame(FrameGraph(c))
        seen = set()
        s, y = sample_data(c, 8192, 49301, seen)
        vs, vy = sample_data(c, 1024, 288492, seen)
        assert seen == set((HERE / "results" / f"fitting_ids_{d}d.txt").read_text().split())
        x = torch.from_numpy(np.concatenate([native.describe(a) for a in np.array_split(s, 128)]))
        vx = torch.from_numpy(np.concatenate([native.describe(a) for a in np.array_split(vs, 16)]))
        for size, context in ((1, True), (1, False), (8, True)):
            tag = f"{d}d_compact{size}" if context else f"{d}d_nocontext"
            torch.manual_seed(19)
            net = Compact(size, context)
            if size == 1:
                opt = torch.optim.LBFGS(
                    net.parameters(), lr=1, max_iter=100, line_search_fn="strong_wolfe"
                )

                def loss():
                    opt.zero_grad()
                    v = (
                        -(net(x).log_softmax(-1) * y).sum(-1).mean()
                        + 0.00002 * net.layer.weight.square().sum()
                    )
                    v.backward()
                    return v

                opt.step(loss)
            else:
                opt = torch.optim.AdamW(net.parameters(), lr=0.012)
                best = float("inf")
                for _ in range(24):
                    for ix in torch.randperm(len(y)).split(128):
                        opt.zero_grad()
                        loss = -(net(x[ix]).log_softmax(-1) * y[ix]).sum(-1).mean()
                        loss.backward()
                        opt.step()
                    with torch.no_grad():
                        val = -(net(vx).log_softmax(-1) * vy).sum(-1).mean().item()
                    if val < best:
                        best = val
                        torch.save(net.state_dict(), HERE / "results" / f"{tag}.pt")
                net.load_state_dict(torch.load(HERE / "results" / f"{tag}.pt", weights_only=True))
            torch.save(net.state_dict(), HERE / "results" / f"{tag}.pt")
            with torch.no_grad():
                losses[tag] = -(net(vx).log_softmax(-1) * vy).sum(-1).mean().item()
            print(tag, losses[tag], flush=True)
    (HERE / "results/compact_losses.json").write_text(json.dumps(losses, indent=2) + "\n")


class CompactSearch(Search):
    def __init__(self, cube):
        super().__init__(cube)
        self.native = self.fast.lib.learned_contacts
        self.native.argtypes = [ctypes.c_int] * 6 + [ctypes.c_void_p] * 9
        self.native.restype = None
        self.single = {}
        ref = cube.walks(6, 5, np.random.default_rng(2381))[0][:, -1]
        for d in (3, 4):
            for size, context in ((1, True), (1, False), (8, True)):
                tag = f"{d}d_compact{size}" if context else f"{d}d_nocontext"
                net = Compact(size, context)
                net.load_state_dict(torch.load(HERE / "results" / f"{tag}.pt", weights_only=True))
                self.models[tag] = net.eval()
                if size == 1:
                    w = net.layer.weight.detach().numpy().ravel()
                    self.single[tag] = np.ascontiguousarray(
                        w if context else w.repeat(3), dtype="float32"
                    )
                    got = self.native_score(ref, tag)
                    with torch.no_grad():
                        want = net(torch.from_numpy(self.fast.describe(ref))).numpy()
                    np.testing.assert_allclose(got, want, atol=3e-5, rtol=2e-5)

    def native_score(self, states, method):
        frames = np.ascontiguousarray(self.fast.g.frames(states), dtype="int16")
        z = np.empty((len(states), self.c.M), dtype="float32")
        self.native(
            len(states),
            *self.fast.args,
            frames.ctypes.data,
            self.single[method].ctypes.data,
            z.ctypes.data,
        )
        return z

    def score(self, states, prior, cfg, method, temp):
        if method in self.single:
            from timed import logp

            p = prior[:, None] + logp(self.native_score(states, method) * temp)
            return p, None, p
        return super().score(states, prior, cfg, method, temp)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=ROOT)
    fit(p.parse_args().repo.resolve())
