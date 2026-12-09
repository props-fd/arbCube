"""Learn which first turn solves the fixed six-piece goal in the fewest moves."""

import argparse
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
MODES = ["flat", "move_mlp", "graph", "rewired", "no_return", "factorized"]
# Each candidate second turn belongs to one of the five faces distinct from the first face.
POWER = torch.tensor([i % 3 for i in range(15)])


def classical(x, mean=0.25):
    candidate = -x.amax(-1) - mean * x.mean(-1)
    return candidate[:, :, 1:].amax(-1) + 0.22 * candidate[:, :, 0]


class Ranker(nn.Module):
    def __init__(self, mode, width=24):
        super().__init__()
        self.mode = mode
        self.width = width
        if mode == "flat":
            self.net = nn.Sequential(
                nn.Linear(18 * 16 * 6, 144),
                nn.LayerNorm(144),
                nn.SiLU(),
                nn.Linear(144, 96),
                nn.SiLU(),
                nn.Linear(96, 18),
            )
        elif mode == "factorized":
            self.cont_mlp = nn.Sequential(
                nn.Linear(15, width * 2), nn.SiLU(), nn.Linear(width * 2, width)
            )
            self.net = nn.Sequential(
                nn.Linear(2 * width + 6, width * 2), nn.SiLU(), nn.Linear(width * 2, 1)
            )
            self.register_buffer("power", nn.functional.one_hot(POWER, 3).float())
        elif mode == "move_mlp":
            self.net = nn.Sequential(
                nn.Linear(16 * 6, width * 3),
                nn.LayerNorm(width * 3),
                nn.SiLU(),
                nn.Linear(width * 3, width * 3),
                nn.SiLU(),
                nn.Linear(width * 3, 1),
            )
        else:
            # Each first-move candidate has six pattern nodes and 15 continuation nodes.
            # An initial pattern node receives the distribution of the adjacent exact distances.
            self.pattern = nn.Sequential(
                nn.Linear(8, width), nn.SiLU(), nn.Linear(width, width)
            )
            self.cont = nn.Sequential(
                nn.Linear(15, width), nn.SiLU(), nn.Linear(width, width)
            )
            self.pattern_out = nn.Sequential(
                nn.Linear(4 * width, width), nn.SiLU(), nn.Linear(width, width)
            )
            self.cont_out = nn.Sequential(
                nn.Linear(4 * width, width), nn.SiLU(), nn.Linear(width, width)
            )
            self.net = nn.Sequential(
                nn.Linear(4 * width + 3, width * 2), nn.SiLU(), nn.Linear(width * 2, 1)
            )
            self.register_buffer("eye", torch.eye(6))
            self.register_buffer("power", nn.functional.one_hot(POWER, 3).float())
            perm = np.stack(
                [np.random.default_rng(102 + i).permutation(15) for i in range(6)],
                axis=1,
            )
            self.register_buffer("shuffle", torch.tensor(perm))

    def forward(self, features):
        x = features.float()
        base = classical(x) * 1.75
        scaled = (x - 5.5) / 1.5
        if self.mode == "flat":
            return base + self.net(scaled.flatten(1))
        if self.mode == "factorized":
            first = scaled[:, :, 0, :]
            child = scaled[:, :, 1:, :]
            power = self.power.expand(*child.shape[:-1], 3)
            h = self.cont_mlp(torch.cat([child, child - first[:, :, None], power], -1))
            z = self.net(torch.cat([h.mean(-2), h.amax(-2), first], -1)).squeeze(-1)
            return base + z
        if self.mode == "move_mlp":
            return base + self.net(scaled.flatten(2)).squeeze(-1)
        x = x.flatten(0, 1)
        scaled = scaled.flatten(0, 1)
        root = scaled[:, 0]
        child = scaled[:, 1:]
        edge = x[:, 1:] - x[:, :1]  # [candidate, second turn, omitted piece]
        power = self.power.expand(len(root), -1, -1)
        node = self.pattern(
            torch.cat(
                [
                    root[..., None],
                    (edge < 0).float().mean(1)[..., None],
                    self.eye.expand(len(root), -1, -1),
                ],
                -1,
            )
        )
        turn = self.cont(torch.cat([child, edge, power], -1))
        if self.mode == "rewired":
            edge = torch.gather(edge, 1, self.shuffle.expand(len(root), -1, -1))
        # Send messages along edges typed by whether the continuation moves the pattern closer, farther or neither.
        relation = torch.stack([(edge < 0), (edge == 0), (edge > 0)], dim=1).float()
        weights = relation / (relation.sum(2, keepdim=True).clamp_min(1))
        to_pattern = (
            (weights.transpose(-2, -1) @ turn[:, None]).transpose(1, 2).flatten(2)
        )
        node2 = node + self.pattern_out(torch.cat([node, to_pattern], -1))
        if self.mode != "no_return":
            weights = relation / (relation.sum(-1, keepdim=True).clamp_min(1))
            to_turn = (weights @ node2[:, None]).transpose(1, 2).flatten(2)
            turn = turn + self.cont_out(torch.cat([turn, to_turn], -1))
        summary = torch.cat(
            [
                node2.mean(1),
                node2.amax(1),
                turn.mean(1),
                turn.amax(1),
                root.amax(1, keepdim=True),
                root.mean(1, keepdim=True),
                child.amax(-1).amin(-1, keepdim=True),
            ],
            -1,
        )
        return base + self.net(summary).reshape(-1, 18)


def get_data(cache, split, device):
    x = np.load(cache / f"{split}-x.npy", mmap_mode="r")
    labels = np.load(cache / f"{split}-labels.npz")
    return torch.as_tensor(np.asarray(x).copy(), device=device), torch.as_tensor(
        labels["y"], device=device
    )


def fit(args):
    n = args.count
    x, y = get_data(args.cache, "train", args.device)
    if n > len(y):
        xx, yy = get_data(args.cache, "additional", args.device)
        extra = n - len(x)
        x = torch.cat([x, xx[:extra]])
        y = torch.cat([y, yy[:extra]])
    else:
        x = x[:n]
        y = y[:n]
    v, vy = get_data(args.cache, "validation", args.device)
    print("rows", len(x), len(v), flush=True)
    torch.set_num_threads(2)
    for mode in args.modes:
        for width in args.width:
            if mode == "flat" and width != args.width[0]:
                continue
            torch.manual_seed(args.seed)
            model = Ranker(mode, width).to(args.device)
            opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.003)
            val = []
            total = 0
            best = float("inf")
            name = f"{mode}_{width}_{len(x)}_{args.seed}"
            t = time.monotonic()
            for epoch in range(args.epochs):
                # Draw a fresh shuffled subset from the named training pool each epoch.
                order = torch.randperm(len(x), device=args.device)[
                    : args.rows_per_epoch
                ]
                model.train()
                for ix in order.split(args.batch):
                    scores = model(x[ix])
                    tar = y[ix].float()
                    logp = scores.log_softmax(1)
                    loss = -((tar / tar.sum(1, keepdim=True)) * logp).sum(1).mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                    total += 1
                if epoch + 1 in [int(0.6 * args.epochs), int(0.85 * args.epochs)]:
                    for g in opt.param_groups:
                        g["lr"] *= 0.5
                model.eval()
                with torch.no_grad():
                    logits = torch.cat([model(t) for t in v.split(args.batch)]).cpu()
                    target = vy.float().cpu()
                    loss = float(
                        -(
                            (target / target.sum(1, keepdim=True))
                            * logits.log_softmax(1)
                        )
                        .sum(1)
                        .mean()
                    )
                    acc = float(target[torch.arange(len(v)), logits.argmax(1)].mean())
                val.append([loss, acc])
                if loss < best:
                    best = loss
                    keep = epoch + 1
                    ck = dict(
                        mode=mode,
                        width=width,
                        state={k: v.cpu() for k, v in model.state_dict().items()},
                    )
                    torch.save(ck, args.out / f"{name}.pt")
                print(
                    name,
                    epoch + 1,
                    round(loss, 4),
                    round(acc, 4),
                    round(time.monotonic() - t, 1),
                    flush=True,
                )
            (args.out / f"{name}.json").write_text(
                json.dumps(
                    dict(
                        model=mode,
                        width=width,
                        training_pool=len(x),
                        examples_per_epoch=min(args.rows_per_epoch, len(x)),
                        updates=total,
                        n_params=sum(p.numel() for p in model.parameters()),
                        device=args.device,
                        seed=args.seed,
                        epochs=args.epochs,
                        selected_epoch=keep,
                        validation=val,
                        elapsed=time.monotonic() - t,
                    ),
                    indent=2,
                )
                + "\n"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    p.add_argument("--width", type=int, nargs="+", default=[12])
    p.add_argument("--count", type=int, default=199999)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--rows-per-epoch", type=int, default=16000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--seed", type=int, default=438)
    p.add_argument("--device", default="cpu")
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    fit(a)
