"""Learn a six-cubie value function from exact scalar depths for subsequent candidate ranking."""

import argparse
import itertools
import json
import time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from observations import HERE
from train_relations import geometry
from value_observations import TRI, PAIR


class ValueNet(nn.Module):
    def __init__(self, kind, w):
        super().__init__()
        self.kind = kind
        self.register_buffer("coords", torch.tensor(geometry()))
        self.register_buffer("pieces", torch.arange(6))
        self.register_buffer("pid", torch.arange(15))
        self.register_buffer("tid", torch.arange(20))
        self.register_buffer("pi", torch.eye(6))
        self.register_buffer("pei", torch.eye(15))
        self.register_buffer("tri", torch.eye(20))
        p = torch.zeros(15, 6)
        t = torch.zeros(20, 6)
        for j, g in enumerate(PAIR):
            p[j, list(g)] = 1
        for j, g in enumerate(TRI):
            t[j, list(g)] = 1
        if kind == "v_rewired":
            rng = torch.Generator().manual_seed(6278)
            p = p[torch.randperm(15, generator=rng)]
            t = t[torch.randperm(20, generator=rng)]
        self.register_buffer("p", p)
        self.register_buffer("t", t)
        self.register_buffer("pairids", torch.tensor(PAIR))
        self.register_buffer(
            "constituent_pairs",
            torch.tensor(
                [[PAIR.index(p) for p in itertools.combinations(t, 2)] for t in TRI]
            ),
            persistent=False,
        )
        self.register_buffer("trids", torch.tensor(TRI))
        self.register_buffer("tritopair", ((t @ p.T) == 2).float())

        def block(i, o):
            return nn.Sequential(nn.Linear(i, 2 * o), nn.SiLU(), nn.Linear(2 * o, o))

        if kind == "v_mlp":
            self.net = nn.Sequential(
                nn.Linear(6 * 24 + 6 + 15 + 20 + 15 + 20 + 15, w * 4),
                nn.LayerNorm(w * 4),
                nn.SiLU(),
                nn.Linear(w * 4, w * 3),
                nn.SiLU(),
                nn.Linear(w * 3, 7),
            )
            return
        self.nodes = block(6 + 24 + 6 + 1, w)
        self.edges = block(15 + 3, w)
        self.triples = block(20 + 2, w)
        self.update_nodes = block(3 * w, w)
        self.update_edges = block(3 * w, w)
        self.update_tri = block(3 * w, w)
        self.net = nn.Sequential(
            nn.Linear(6 * w, w * 3), nn.SiLU(), nn.Linear(w * 3, 7)
        )

    def forward(self, x):
        idx = x[:, :6].long()
        pose = nn.functional.one_hot(idx, 24).float()
        single = x[:, 6:12].float()
        pair = x[:, 12:27].float()
        tri = x[:, 27:].float()
        xyz = self.coords[self.pieces, idx]
        coord = xyz[:, :, :3]
        pos = (coord > 0).float()
        neg = (coord < 0).float()
        adjacent = (pos @ pos.transpose(1, 2) + neg @ neg.transpose(1, 2))[
            :, self.pairids[:, 0], self.pairids[:, 1]
        ]
        coll_pair = pair - single[:, self.pairids].amax(-1)
        # Extra moves needed to solve a triple beyond its hardest constituent pair.
        coll_tri = tri - pair[:, self.constituent_pairs].amax(-1)
        if self.kind == "v_mlp":
            return self.net(
                torch.cat(
                    [
                        pose.flatten(1),
                        single / 3,
                        pair / 4,
                        tri / 5,
                        adjacent,
                        coll_tri,
                        coll_pair,
                    ],
                    1,
                )
            )
        n = self.nodes(
            torch.cat(
                [self.pi.expand(len(x), -1, -1), pose, xyz, (single / 3).unsqueeze(-1)],
                2,
            )
        )
        e = self.edges(
            torch.cat(
                [
                    self.pei.expand(len(x), -1, -1),
                    torch.stack([adjacent, pair / 4, coll_pair], -1),
                ],
                2,
            )
        )
        t = self.triples(
            torch.cat(
                [self.tri.expand(len(x), -1, -1), torch.stack([tri / 5, coll_tri], -1)],
                2,
            )
        )
        if self.kind != "v_factor":
            n = n + self.update_nodes(
                torch.cat([n, self.p.T @ e / 5, self.t.T @ t / 10], -1)
            )
            e = e + self.update_edges(
                torch.cat([e, self.p @ n / 2, self.tritopair.T @ t / 4], -1)
            )
            t = t + self.update_tri(
                torch.cat([t, self.t @ n / 3, self.tritopair @ e / 3], -1)
            )
        return self.net(
            torch.cat(
                [n.mean(1), n.amax(1), e.mean(1), e.amax(1), t.mean(1), t.amax(1)], 1
            )
        )


def get(a, k):
    labfile = (
        a.cache / "value-extra.npz"
        if k == "value-extra"
        else a.labels / f"{k}-labels.npz"
    )
    x = torch.as_tensor(np.load(a.cache / f"v-{k}.npy"), device=a.device)
    d = torch.as_tensor(np.load(labfile)["d"].astype(np.int64), device=a.device)
    gap = d - x[:, 27:].amax(-1).long()
    assert int(gap.min()) >= 0 and int(gap.max()) < 7
    return x, gap


def main(a):
    torch.set_num_threads(2)
    xx, yy = zip(*(get(a, k) for k in ["train", "additional", "value-extra"]))
    x = torch.cat(xx)
    y = torch.cat(yy)
    vx, vy = get(a, "validation")
    for m in a.mode:
        for w in a.width:
            torch.manual_seed(a.seed)
            gen = torch.Generator().manual_seed(a.seed)
            net = ValueNet(m, w).to(a.device)
            opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.001)
            best = 1e9
            hist = []
            start = time.monotonic()
            for epoch in range(a.epochs):
                net.train()
                for ix in torch.randperm(len(y), generator=gen)[: a.rows].split(
                    a.batch
                ):
                    ix = ix.to(a.device)
                    out = net(x[ix])
                    loss = nn.functional.cross_entropy(out, y[ix])
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                with torch.inference_mode():
                    zz = torch.cat([net(chunk) for chunk in vx.split(a.batch)])
                    v = float(nn.functional.cross_entropy(zz, vy))
                    acc = float((zz.argmax(1) == vy).float().mean())
                hist.append([v, acc])
                if v < best:
                    best = v
                    torch.save(
                        dict(
                            kind=m,
                            width=w,
                            state={k: p.cpu() for k, p in net.state_dict().items()},
                        ),
                        a.out / f"{m}-{w}-{a.seed}.pt",
                    )
                if epoch + 1 in [int(0.6 * a.epochs), int(0.85 * a.epochs)]:
                    for g in opt.param_groups:
                        g["lr"] *= 0.5
                print(
                    m,
                    w,
                    epoch + 1,
                    round(v, 4),
                    round(acc, 4),
                    round(time.monotonic() - start, 1),
                    flush=True,
                )
            (a.out / f"{m}-{w}-{a.seed}.json").write_text(
                json.dumps(
                    dict(
                        kind=m,
                        width=w,
                        training_pool=len(x),
                        training_per_epoch=a.rows,
                        epochs=a.epochs,
                        batch=a.batch,
                        seed=a.seed,
                        device=a.device,
                        validation=hist,
                    ),
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument(
        "--mode", nargs="+", default=["v_graph", "v_rewired", "v_factor", "v_mlp"]
    )
    p.add_argument("--width", nargs="+", type=int, default=[24])
    p.add_argument("--rows", type=int, default=96000)
    p.add_argument("--epochs", type=int, default=15)
    p.add_argument("--seed", type=int, default=116)
    p.add_argument("--batch", type=int, default=1024)
    p.add_argument("--device", default="cpu")
    main(p.parse_args())
