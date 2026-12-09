"""Train matched human move predictors with validation-selected architecture and width."""

import argparse
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

KINDS = ("flat", "local", "graph", "deep", "rewired")
N_HISTORY = 4


class Policy(nn.Module):
    def __init__(self, kind, width, arrays):
        super().__init__()
        self.kind = kind
        pairs = torch.tensor(
            arrays["rewired" if kind == "rewired" else "pairs"], dtype=torch.long
        )
        self.register_buffer("pairs", pairs)
        inc = F.one_hot(pairs, 20).sum(1).T.float()
        self.register_buffer("incidence", inc / inc.sum(1, keepdim=True))
        self.register_buffer("prior", torch.from_numpy(arrays["prior"]))
        self.register_buffer("groups", torch.from_numpy(arrays["groups"] // 9))
        self.token = nn.Embedding(216, width)
        self.slot = nn.Parameter(torch.randn(20, width) * 0.08)
        self.history = nn.Embedding(28, 16)
        self.project = nn.Linear(width + 21, width)
        self.ctx = nn.Sequential(
            nn.Linear(36 + 16 * N_HISTORY, 64), nn.LayerNorm(64), nn.SiLU()
        )
        if kind == "local":
            self.local = nn.Sequential(nn.Linear(width + 4, width), nn.SiLU())
        layers = 2 if kind == "deep" else 1
        if kind in ("graph", "rewired", "deep"):
            self.messages = nn.ModuleList(
                [nn.Linear(2 * width + 4, width) for _ in range(layers)]
            )
            self.updates = nn.ModuleList(
                [
                    nn.Sequential(nn.Linear(2 * width, width), nn.SiLU())
                    for _ in range(layers)
                ]
            )
            self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(layers)])
            self.read = nn.Linear(44 * width + 64, 256)
        else:
            # The same 96 flags are present at every width. The dense model has unrestricted cross-piece interactions.
            self.read = nn.Linear(20 * width + 96 + 64, 384 if kind == "flat" else 320)
        dim = self.read.out_features
        self.hidden = nn.Sequential(
            nn.LayerNorm(dim),
            nn.SiLU(),
            nn.Dropout(0.12),
            nn.Linear(dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
        )
        self.move = nn.Linear(160, 27)
        self.stage = nn.Linear(160, 7)
        self.expert = nn.Linear(160, 7 * 27)

    def forward(self, code, quality, centers, hist):
        c = torch.stack([code // 36, (code // 6) % 6, code % 6], -1)
        one_hot = F.one_hot(c, 6).flatten(2)
        node = F.silu(
            self.project(
                torch.cat([self.token(code) + self.slot, one_hot, c == self.groups], -1)
            )
        )
        q = quality.float()
        ctx = self.ctx(
            torch.cat(
                [F.one_hot(centers, 6).flatten(1), self.history(hist).flatten(1)], 1
            )
        )
        if self.kind in ("graph", "rewired", "deep"):
            for update, message, norm in zip(self.updates, self.messages, self.norms):
                left, right = self.pairs.T
                edge = F.silu(
                    message(torch.cat([node[:, left], node[:, right], q], -1))
                )
                node = norm(node + update(torch.cat([node, self.incidence @ edge], -1)))
            x = torch.cat([node.flatten(1), edge.flatten(1), ctx], 1)
        else:
            if self.kind == "local":
                # One feature transform per piece plus the same flattened pair observables.
                node = node + self.local(
                    torch.cat(
                        [
                            node,
                            c == self.groups,
                            (c == self.groups).all(-1, keepdim=True),
                        ],
                        -1,
                    )
                )
            x = torch.cat([node.flatten(1), q.flatten(1), ctx], 1)
        z = self.hidden(self.read(x))
        base = self.move(z) + self.prior[hist[:, -2], hist[:, -1]]
        stage = self.stage(z)
        conditional = self.expert(z).reshape(-1, 7, 27) + base[:, None, :]
        logp = torch.logsumexp(
            conditional.log_softmax(-1) + stage.log_softmax(-1)[:, :, None], 1
        )
        return logp, stage, conditional


class Data:
    def __init__(self, source, device):
        self.raw = np.load(source)
        self.fields = [
            torch.as_tensor(self.raw[k], device=device)
            for k in ("codes", "quality", "centers", "history")
        ]
        self.labels = torch.as_tensor(self.raw["move"].astype(np.int64), device=device)
        self.stages = torch.as_tensor(self.raw["stage"].astype(np.int64), device=device)
        split = self.raw["split"]
        self.train = np.flatnonzero(split == 0)
        self.val = np.sort(
            np.random.default_rng(835).choice(
                np.flatnonzero(split == 1), 8192, replace=False
            )
        )
        self.test = np.flatnonzero(split == 2)

    def x(self, ix):
        return [s[ix].long() for s in self.fields]


@torch.inference_mode()
def predict(net, d, rows):
    net.eval()
    preds = [
        net(*d.x(indices))[0].cpu()
        for indices in np.array_split(rows, max(1, (len(rows) + 511) // 512))
    ]
    return torch.cat(preds)


def fit(kind, width, seed, d, args):
    device = d.labels.device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Policy(kind, width, d.raw).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0016, weight_decay=0.01)
    group = args.batch
    history = []
    best = np.inf
    path = args.out / f"{kind}-{width}-{seed}"
    t = monotonic()
    for epoch in range(1, args.epochs + 1):
        net.train()
        for ix in np.array_split(
            rng.permutation(d.train), (len(d.train) + group - 1) // group
        ):
            target = d.labels[ix]
            stage = d.stages[ix]
            logp, stage_scores, experts = net(*d.x(ix))
            batch_ix = torch.arange(len(ix), device=device)
            loss = (
                F.nll_loss(logp, target)
                + 0.35 * F.cross_entropy(stage_scores, stage)
                + 0.20 * F.cross_entropy(experts[batch_ix, stage], target)
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3)
            opt.step()
        if epoch in (int(args.epochs * 0.65), int(args.epochs * 0.85)):
            for g in opt.param_groups:
                g["lr"] *= 0.5
        p = predict(net, d, d.val)
        y = d.labels[d.val].cpu()
        nll = F.nll_loss(p, y).item()
        acc = (p.argmax(1) == y).float().mean().item()
        history.append(dict(epoch=epoch, val_nll=nll, val_accuracy=acc))
        if nll < best:
            best = nll
            torch.save(
                dict(
                    kind=kind,
                    width=width,
                    seed=seed,
                    weights={k: v.detach().cpu() for k, v in net.state_dict().items()},
                ),
                path.with_suffix(".pt"),
            )
        print(
            kind,
            width,
            seed,
            epoch,
            round(nll, 4),
            round(acc, 4),
            round(monotonic() - t, 1),
            flush=True,
        )
    log = dict(
        validation=history,
        seed=seed,
        kind=kind,
        width=width,
        training_cases=len(d.train),
        parameters=sum(p.numel() for p in net.parameters()),
        iterations=args.epochs * ((len(d.train) + group - 1) // group),
        device=str(device),
        gpu=torch.cuda.get_device_name(0) if device.type == "cuda" else str(device),
        gradient_device=str(net.move.weight.grad.device),
        optimizer_state_device=str(opt.state[net.move.weight]["exp_avg"].device),
        seconds=monotonic() - t,
    )
    path.with_suffix(".json").write_text(json.dumps(log, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--configs", nargs="+", required=True, help="Each entry is kind:width:seed"
    )
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=768)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.device == "cuda":
        torch.set_float32_matmul_precision("high")
    args.out.mkdir(parents=True, exist_ok=True)
    dataset = Data(args.data, args.device)
    for cfg in args.configs:
        kind, width, seed = cfg.split(":")
        if kind not in KINDS:
            raise ValueError(kind)
        fit(kind, int(width), int(seed), dataset, args)


if __name__ == "__main__":
    main()
