"""Fit matched two-turn rankers with validation-only selection."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
GRID = {
    "flat": [(48, 2)],
    "shared": [(24, 2), (48, 2), (80, 2)],
    "graph": [(16, 1), (24, 2), (48, 2)],
    "rewired": [(16, 1), (24, 2), (48, 2)],
}


def unpack(z):
    return z["x"].reshape(-1, 6, 7, 2), z["y"].reshape(-1, 6).astype("f4")


def metrics(scores, y):
    norm = scores - logsumexp(scores, axis=1, keepdims=True)
    return {
        "ce": float(-np.mean((y * norm).sum(1) / y.sum(1))),
        "accuracy": float(y[np.arange(len(y)), scores.argmax(1)].mean()),
    }


def classical_grid(x):
    mask = x[..., 0] != 255
    a = x.astype(np.float32)
    root = a[:, :, 0]
    leaf = a[:, :, 1:]
    out = []
    for w in [0.0, 0.1, 0.25, 0.5, 1.0]:
        r = root.max(-1) + w * root.mean(-1)
        q = leaf.max(-1) + w * leaf.mean(-1)
        u = np.where(mask[:, :, 1:], q, 1e4).min(2) + 1
        for beta in [0.0, 0.1, 0.3, 0.6, 1.0]:
            value = -np.maximum(u, r) - beta * r
            for temp in [1.0, 3.0, 6.0]:
                out.append(
                    ((w, beta, temp), np.where(mask[:, :, 0], value * temp, -1e4))
                )
    return out


def geometry(x):
    mask = x[:, :, :, 0] != 255
    raw = np.where(mask[..., None], x, 0).astype(np.float32)
    root = raw[:, :, 0]
    leaf = raw[:, :, 1:]
    good = mask[:, :, 1:]
    f = [root[:, :, 0], root[:, :, 1], root.max(-1), root.min(-1), good.sum(-1)]
    for v in (leaf[..., 0], leaf[..., 1], leaf.max(-1), leaf.min(-1), leaf.mean(-1)):
        lo = np.where(good, v, 100).min(-1)
        mean = (v * good).sum(-1) / good.sum(-1).clip(1)
        hi = np.where(good, v, -100).max(-1)
        f.extend([lo, mean, hi, ((v == lo[:, :, None]) & good).sum(-1)])
    return np.stack(f, -1).astype("f4"), mask[:, :, 0]


def fit_classical(tr, va, out):
    x, y = tr
    vx, vy = va
    v = classical_grid(vx)
    stats = [{**metrics(s, vy), "params": p} for p, s in v]
    pick = min(stats, key=lambda r: r["ce"])
    f, good = geometry(x)
    vf, vg = geometry(vx)
    mean = f[good].mean(0)
    std = f[good].std(0).clip(0.02)
    f = (f - mean) / std
    tar = y / y.sum(1, keepdims=True)

    def get_fit(reg):
        def fn(w):
            z = np.where(good, f @ w, -1000)
            l = z - logsumexp(z, axis=1, keepdims=True)
            diff = np.exp(l) - tar
            return -(tar * l).sum(1).mean() + 0.5 * reg * w @ w, np.einsum(
                "ij,ijk->k", diff, f
            ) / len(y) + reg * w

        fit = minimize(
            fn,
            np.zeros(f.shape[-1]),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": 90},
        )
        return fit.x

    candidates = []
    for reg in (0.001, 0.02):
        w = get_fit(reg)
        q = np.where(vg, (vf - mean) / std @ w, -1000)
        candidates.append((metrics(q, vy), reg, w))
    sel = min(candidates, key=lambda r: r[0]["ce"])
    np.savez_compressed(out / "linear.npz", mean=mean, std=std, w=sel[2])
    (out / "classical.json").write_text(
        json.dumps(
            {
                "grid": stats,
                "chosen_grid": pick,
                "linear": [{"metrics": v, "reg": r} for v, r, _ in candidates],
                "chosen_reg": sel[1],
            },
            indent=2,
        )
        + "\n"
    )
    print("classical", pick, sel[:2], flush=True)


class Rank(nn.Module):
    def __init__(self, kind, width, layers):
        super().__init__()
        self.kind = kind
        self.register_buffer("identity", torch.eye(6))
        # Every model receives the same first-turn and continuation legality, distances and move identities.
        if kind == "flat":
            self.flat = nn.Sequential(
                nn.Linear(6 * 7 * 3, width * 2),
                nn.LayerNorm(width * 2),
                nn.SiLU(),
                nn.Linear(width * 2, width * 2),
                nn.SiLU(),
                nn.Linear(width * 2, 6),
            )
        elif kind == "shared":
            self.mlp = nn.Sequential(
                nn.Linear(7 * 3 + 6, width * 2),
                nn.LayerNorm(width * 2),
                nn.SiLU(),
                nn.Linear(width * 2, width * 2),
                nn.SiLU(),
                nn.Linear(width * 2, 1),
            )
        else:
            self.leaf = nn.Sequential(
                nn.Linear(9, width), nn.SiLU(), nn.Linear(width, width)
            )
            self.parent = nn.Sequential(
                nn.Linear(9, width), nn.SiLU(), nn.Linear(width, width)
            )
            self.update = nn.ModuleList(
                nn.Sequential(
                    nn.Linear(width * 3, width), nn.SiLU(), nn.Linear(width, width)
                )
                for _ in range(layers)
            )
            self.send = nn.ModuleList(
                nn.Linear(width, width) for _ in range(layers - 1)
            )
            self.head = nn.Sequential(
                nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 1)
            )
            self.register_buffer("shift", torch.tensor([1, 4, 5, 3, 2, 1]))

    def forward(self, x):
        valid = x[..., 0] != 255
        a = torch.where(valid[..., None], (x.float() - 6.0) / 3.0, 0.0)
        z = torch.cat([a, valid.float()[..., None]], -1)
        root_valid = valid[:, :, 0]
        r = x[:, :, 0].float()
        leaf = x[:, :, 1:].float()
        back = (leaf.amax(-1) + 0.25 * leaf.mean(-1)).amin(-1) + 1
        base = -2.0 * (
            torch.maximum(back, r.amax(-1) + 0.25 * r.mean(-1))
            + 0.2 * (r.amax(-1) + 0.25 * r.mean(-1))
        )
        if self.kind == "flat":
            h = self.flat(z.flatten(1))
        elif self.kind == "shared":
            h = self.mlp(
                torch.cat([z.flatten(2), self.identity.expand(len(x), -1, -1)], -1)
            ).squeeze(-1)
        else:
            p = self.parent(
                torch.cat([z[:, :, 0], self.identity.expand(len(x), -1, -1)], -1)
            )
            l = self.leaf(
                torch.cat([z[:, :, 1:], self.identity.expand(len(x), 6, -1, -1)], -1)
            )
            m = valid[:, :, 1:]
            if self.kind == "rewired":
                # Route a child to another first-turn parent, preserving each second-turn column.
                index = (
                    torch.arange(6, device=x.device)[:, None] + self.shift[None, :]
                ) % 6
                col = torch.arange(6, device=x.device).expand(6, -1)
                l = l[:, index, col]
                m = m[:, index, col]
            for i, layer in enumerate(self.update):
                pooled = (l * m[..., None]).sum(2) / m.sum(2, keepdim=True).clamp_min(1)
                peak = l.masked_fill(~m[..., None], -1000.0).amax(2)
                peak = torch.where(m.any(2, keepdim=True), peak, 0.0)
                p = p + layer(torch.cat([p, pooled, peak], -1))
                if i < len(self.send):
                    l = l + self.send[i](p)[:, :, None, :]
            h = self.head(p).squeeze(-1)
        return (base + h).masked_fill(~root_valid, -1000.0)


def fit_one(tr, va, kind, w, l, epochs, seed, device, out):
    x, y = tr
    vx, vy = va
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = Rank(kind, w, l).to(device)
    op = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.002)
    tx = torch.as_tensor(x, device=device)
    ty = torch.as_tensor(y, device=device)
    tv = torch.as_tensor(vx, device=device)
    tag = f"{kind}_{w}_{l}_{seed}"
    best = np.inf
    logs = []
    for e in range(epochs):
        ids = rng.permutation(len(tx))
        for ix in np.array_split(ids, (len(ids) + 511) // 512):
            o = net(tx[ix])
            tar = ty[ix]
            loss = -(tar * o.log_softmax(1)).sum(1).div(tar.sum(1)).mean()
            op.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
            op.step()
        if e + 1 in (int(epochs * 0.6), int(epochs * 0.85)):
            for pg in op.param_groups:
                pg["lr"] *= 0.4
        with torch.inference_mode():
            scores = torch.cat([net(chunk).cpu() for chunk in tv.split(512)]).numpy()
        row = metrics(scores, vy)
        logs.append(row)
        if row["ce"] < best:
            best = row["ce"]
            torch.save(
                dict(
                    params={k: v.detach().cpu() for k, v in net.state_dict().items()},
                    kind=kind,
                    width=w,
                    layers=l,
                ),
                out / f"{tag}.pt",
            )
    rec = dict(
        kind=kind,
        width=w,
        layers=l,
        seed=seed,
        epochs=epochs,
        parameters=sum(v.numel() for v in net.parameters()),
        validation=logs,
        selection_loss=best,
    )
    (out / f"{tag}.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(tag, min(logs, key=lambda q: q["ce"]), flush=True)


def main(args):
    tr, va = [unpack(np.load(args.cache / f"{s}.npz")) for s in ["train", "validation"]]
    args.out.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(args.threads)
    if args.classical:
        fit_classical(tr, va, args.out)
    for k in args.models:
        for w, l in GRID[k]:
            fit_one(tr, va, k, w, l, args.epochs, args.seed, args.device, args.out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--models", nargs="*", choices=list(GRID), default=list(GRID))
    p.add_argument("--classical", action="store_true")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=931)
    p.add_argument("--epochs", type=int, default=11)
    p.add_argument("--threads", type=int, default=3)
    with threadpool_limits(limits=2):
        main(p.parse_args())
