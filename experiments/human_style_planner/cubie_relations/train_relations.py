"""Train first-turn rankers against all exact shortest opening moves."""

import argparse
import itertools
import json
import time
import numpy as np
import torch
from torch import nn
from pathlib import Path
from observations import HERE, GOAL_S, LOCATION, EDGES, CORNERS
from cube import TILES

MODES = [
    "graph",
    "rewired",
    "no_incidence",
    "shared",
    "flat",
    "conflict_graph",
    "conflict_rewired",
    "conflict_mlp",
    "conflict_factor",
    "conflict_flat",
]
GROUPS = list(itertools.combinations(range(6), 3))


def geometry():
    coords = np.zeros((6, 24, 6), np.float32)
    for p in range(6):
        for g in EDGES if p < 5 else CORNERS:
            for v in g:
                coord, norm = TILES[v]
                coords[p, LOCATION[p][v]] = [*coord, *norm]
    return coords


def classical_scores(h, w=0.25, b=0.22):
    d = h[..., 0] + w * h[..., 1] / 20
    return -d[:, :, 1:].amin(-1) - b * d[:, :, 0]


class Network(nn.Module):
    def __init__(self, kind, width):
        super().__init__()
        self.kind = kind
        self.width = width
        self.register_buffer("coords", torch.tensor(geometry()))
        self.register_buffer(
            "center", torch.tensor([3.0, 3.0, 5.0, 2.0, 58.0, 3.0, 3.0, 3.0])
        )
        self.register_buffer(
            "scale", torch.tensor([1.35, 2.0, 3.0, 2.0, 20.0, 1.35, 1.35, 1.35])
        )
        self.register_buffer("pieces", torch.arange(6))
        inc = torch.zeros(20, 6)
        for i, g in enumerate(GROUPS):
            inc[i, list(g)] = 1
        if kind in ["rewired", "conflict_rewired"]:
            inc = inc[torch.randperm(20, generator=torch.Generator().manual_seed(351))]
        self.register_buffer("inc", inc)
        self.register_buffer("targets", torch.tensor(geometry()[np.arange(6), GOAL_S]))
        self.register_buffer("eye", torch.eye(6))
        self.register_buffer("triple_eye", torch.eye(20))
        if kind.startswith("conflict"):
            self.register_buffer(
                "trits",
                torch.tensor(
                    [[(i // (3**j)) % 3 - 1 for j in range(3)] for i in range(27)],
                    dtype=torch.float32,
                ),
            )
            self.register_buffer(
                "shuffle",
                torch.stack(
                    [
                        torch.randperm(
                            15, generator=torch.Generator().manual_seed(j + 9092)
                        )
                        for j in range(20)
                    ]
                ),
            )
            self.register_buffer(
                "pi", torch.tensor([a for a, b in itertools.combinations(range(6), 2)])
            )
            self.register_buffer(
                "pj", torch.tensor([b for a, b in itertools.combinations(range(6), 2)])
            )
            self.feat_mlp = nn.Sequential(
                nn.Linear(28, width), nn.SiLU(), nn.Linear(width, width)
            )
            self.turn_mlp = nn.Sequential(
                nn.Linear(22, width), nn.SiLU(), nn.Linear(width, width)
            )
            self.atom_mlp = nn.Sequential(
                nn.Linear(18, width), nn.SiLU(), nn.Linear(width, width)
            )
            self.atoms_out = nn.Sequential(
                nn.Linear(width * 3, width * 2), nn.SiLU(), nn.Linear(width * 2, width)
            )
            self.patterns_out = nn.Sequential(
                nn.Linear(width * 2, width * 2), nn.SiLU(), nn.Linear(width * 2, width)
            )
            self.turn_out = nn.Sequential(
                nn.Linear(width * 4, width * 2), nn.SiLU(), nn.Linear(width * 2, width)
            )
            self.score = nn.Sequential(
                nn.Linear(6 * width + 32, width * 3), nn.SiLU(), nn.Linear(width * 3, 1)
            )
            if kind in ["conflict_mlp", "conflict_flat"]:
                units = 2 * width if kind == "conflict_flat" else 4 * width
                k = 6 * 6 + 15 + 160 + 32 + 300
                self.dense = nn.Sequential(
                    nn.Linear(k * (18 if kind == "conflict_flat" else 1), units),
                    nn.LayerNorm(units),
                    nn.SiLU(),
                    nn.Linear(units, units),
                    nn.SiLU(),
                    nn.Linear(units, 18 if kind == "conflict_flat" else 1),
                )
            return
        if kind == "flat":
            self.net = nn.Sequential(
                nn.Linear(18 * (6 * 6 + 15 + 160 + 32), 72),
                nn.LayerNorm(72),
                nn.SiLU(),
                nn.Linear(72, 48),
                nn.SiLU(),
                nn.Linear(48, 18),
            )
            return
        if kind == "shared":
            self.net = nn.Sequential(
                nn.Linear(6 * 6 + 15 + 160 + 32, width * 4),
                nn.LayerNorm(width * 4),
                nn.SiLU(),
                nn.Linear(4 * width, 3 * width),
                nn.SiLU(),
                nn.Linear(3 * width, 1),
            )
            return
        self.piece = nn.Sequential(
            nn.Linear(18, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.triple = nn.Sequential(
            nn.Linear(28, width), nn.SiLU(), nn.Linear(width, width)
        )
        self.piece_update = nn.Sequential(
            nn.Linear(3 * width, width * 2), nn.SiLU(), nn.Linear(width * 2, width)
        )
        self.triple_update = nn.Sequential(
            nn.Linear(2 * width, width * 2), nn.SiLU(), nn.Linear(width * 2, width)
        )
        self.head = nn.Sequential(
            nn.Linear(4 * width + 32, width * 2), nn.SiLU(), nn.Linear(2 * width, 1)
        )

    def forward(self, x):
        b = len(x)
        pose = x[:, :, :6].long().reshape(-1, 6)
        nodes = self.coords[self.pieces, pose]
        xy = nodes[:, :, :3]
        # Inner product counts shared signed layer axes minus opposing layers;
        # positive unit/greater values mean these pieces can be affected together.
        # Build exact co-membership in a face directly from signed coordinates.
        plus = (xy > 0).float()
        minus = (xy < 0).float()
        adjacent = (plus @ plus.transpose(1, 2) + minus @ minus.transpose(1, 2)) * (
            1 - self.eye
        )
        geom = adjacent[
            :,
            self.pieces.new_tensor([u for u, v in itertools.combinations(range(6), 2)]),
            self.pieces.new_tensor([v for u, v in itertools.combinations(range(6), 2)]),
        ]
        h = x[:, :, 6:38].float().reshape(b, 18, 16, 2)
        base = classical_scores(h) * 1.8
        bounds = torch.stack(
            [h[:, :, :, 0] - 5, (h[:, :, :, 1] - 65) / 20], -1
        ).reshape(-1, 32)
        feat = (x[:, :, 38:198].float().reshape(-1, 20, 8) - self.center) / self.scale
        if self.kind.startswith("conflict"):
            deltas = self.trits[x[:, :, 198:].long()].reshape(-1, 20, 15)
            if self.kind in ["conflict_mlp", "conflict_flat"]:
                inputs = torch.cat(
                    [
                        nodes.flatten(1),
                        geom,
                        feat.flatten(1),
                        bounds,
                        deltas.flatten(1),
                    ],
                    1,
                ).reshape(b, 18, -1)
                if self.kind == "conflict_flat":
                    return base + self.dense(inputs.flatten(1))
                return base + self.dense(inputs).squeeze(-1)
            trip = self.feat_mlp(
                torch.cat([feat, self.triple_eye.expand(len(pose), -1, -1)], -1)
            )
            pieces = self.atom_mlp(
                torch.cat(
                    [
                        nodes,
                        self.targets.expand(len(pose), -1, -1),
                        self.eye.expand(len(pose), -1, -1),
                    ],
                    -1,
                )
            )
            bounds_child = bounds.reshape(-1, 16, 2)[:, 1:]
            turns = self.turn_mlp(torch.cat([deltas.transpose(1, 2), bounds_child], -1))
            if self.kind != "conflict_factor":
                near = adjacent @ pieces / adjacent.sum(-1, keepdim=True).clamp_min(1)
                pieces = pieces + self.atoms_out(
                    torch.cat([pieces, near, self.inc.T @ trip / 10], -1)
                )
                trip = trip + self.patterns_out(
                    torch.cat([trip, self.inc @ pieces / 3], -1)
                )
                if self.kind == "conflict_rewired":
                    deltas = torch.gather(
                        deltas, 2, self.shuffle.expand(len(pose), -1, -1)
                    )
                rel = (
                    torch.stack([deltas < 0, deltas == 0, deltas > 0], 1)
                    .float()
                    .transpose(-1, -2)
                )
                msg = (rel / rel.sum(-1, keepdim=True).clamp_min(1)) @ trip[:, None]
                turns = turns + self.turn_out(
                    torch.cat([turns, msg.transpose(1, 2).flatten(2)], -1)
                )
            summary = torch.cat(
                [
                    pieces.mean(1),
                    pieces.amax(1),
                    trip.mean(1),
                    trip.amax(1),
                    turns.mean(1),
                    turns.amax(1),
                    bounds,
                ],
                -1,
            )
            return base + self.score(summary).reshape(b, 18)
        if self.kind in ["shared", "flat"]:
            inputs = torch.cat(
                [nodes.flatten(1), geom, feat.flatten(1), bounds], 1
            ).reshape(b, 18, -1)
            if self.kind == "flat":
                return base + self.net(inputs.flatten(1))
            return base + self.net(inputs).squeeze(-1)
        pieces = self.piece(
            torch.cat(
                [
                    nodes,
                    self.targets.expand(len(pose), -1, -1),
                    self.eye.expand(len(pose), -1, -1),
                ],
                -1,
            )
        )
        trip = self.triple(
            torch.cat([feat, self.triple_eye.expand(len(pose), -1, -1)], -1)
        )
        near = adjacent @ pieces / adjacent.sum(-1, keepdim=True).clamp_min(1)
        incoming = self.inc.T @ trip / 10
        if self.kind == "no_incidence":
            incoming = trip.mean(1, keepdim=True).expand_as(pieces)
        pieces = pieces + self.piece_update(torch.cat([pieces, near, incoming], -1))
        back = self.inc @ pieces / 3
        if self.kind == "no_incidence":
            back = pieces.mean(1, keepdim=True).expand_as(trip)
        trip = trip + self.triple_update(torch.cat([trip, back], -1))
        pooled = torch.cat(
            [pieces.mean(1), pieces.amax(1), trip.mean(1), trip.amax(1), bounds], -1
        )
        return base + self.head(pooled).reshape(b, 18)


def tensors(cache, labels, k, device, packed=False):
    raw = np.load(cache / f"{k}.npy")
    if packed:
        raw = np.concatenate(
            [raw, np.load(cache / f"{k}-mask.npy").reshape(len(raw), 18, 100)], -1
        )
    return (
        torch.as_tensor(raw, device=device),
        torch.as_tensor(np.load(labels / f"{k}-labels.npz")["y"], device=device),
    )


def main(a):
    a.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(2)
    packed = a.mode[0].startswith("conflict")
    assert all(m.startswith("conflict") == packed for m in a.mode)
    xx, yy = zip(
        *(
            tensors(a.cache, a.labels, k, a.device, packed)
            for k in ["train", "additional"]
        )
    )
    x = torch.cat(xx)
    y = torch.cat(yy)
    del xx, yy
    vx, vy = tensors(a.cache, a.labels, "validation", a.device, packed)
    for kind in a.mode:
        for w in a.width:
            if kind == "flat" and w != a.width[0]:
                continue
            t = time.monotonic()
            torch.manual_seed(a.seed)
            np.random.seed(a.seed)
            model = Network(kind, w).to(a.device)
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=0.002, weight_decay=0.002
            )
            gen = torch.Generator().manual_seed(a.seed)
            hist = []
            best = 1e10
            name = f"{kind}-{w}-{a.seed}"
            for epoch in range(a.epochs):
                order = torch.randperm(len(y), generator=gen)[: a.rows].split(a.batch)
                model.train()
                for idx in order:
                    logits = model(x[idx.to(a.device)])
                    target = y[idx.to(a.device)].float()
                    loss = (
                        -(
                            (target / target.sum(-1, keepdim=True))
                            * logits.log_softmax(-1)
                        )
                        .sum(1)
                        .mean()
                    )
                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    optimizer.step()
                model.eval()
                with torch.no_grad():
                    logits = torch.cat([model(v) for v in vx.split(a.batch)])
                    loss = float(
                        -((vy / vy.sum(-1, keepdim=True)) * logits.log_softmax(-1))
                        .sum(1)
                        .mean()
                    )
                    acc = float(
                        vy[torch.arange(len(vy), device=a.device), logits.argmax(1)]
                        .float()
                        .mean()
                    )
                hist.append([loss, acc])
                if loss < best:
                    best = loss
                    torch.save(
                        dict(
                            kind=kind,
                            width=w,
                            state={k: t.cpu() for k, t in model.state_dict().items()},
                        ),
                        a.out / (name + ".pt"),
                    )
                if epoch + 1 in [int(0.65 * a.epochs), int(0.85 * a.epochs)]:
                    for g in optimizer.param_groups:
                        g["lr"] *= 0.5
                print(
                    name,
                    epoch + 1,
                    round(loss, 3),
                    round(acc, 4),
                    round(time.monotonic() - t, 1),
                    flush=True,
                )
            (a.out / (name + ".json")).write_text(
                json.dumps(
                    dict(
                        kind=kind,
                        width=w,
                        seed=a.seed,
                        sample_pool=len(y),
                        examples_per_epoch=a.rows,
                        batch=a.batch,
                        epochs=a.epochs,
                        parameters=sum(
                            t.numel() for t in model.parameters() if t.grad is not None
                        ),
                        device=a.device,
                        validation=hist,
                        elapsed=time.monotonic() - t,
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
    p.add_argument("--mode", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--width", type=int, nargs="+", default=[16])
    p.add_argument("--seed", type=int, default=972)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--rows", type=int, default=32000)
    p.add_argument("--batch", type=int, default=384)
    p.add_argument("--device", default="cpu")
    main(p.parse_args())
