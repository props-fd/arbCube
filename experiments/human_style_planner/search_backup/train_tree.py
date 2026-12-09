"""Validation-first architecture, depth and width search for the continuation-tree ranker."""

import argparse
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F
from scipy.optimize import minimize
from scipy.special import logsumexp

from models import TreePolicy, classical_features

HERE = Path(__file__).resolve().parent


def tune_linear(x, y, regularizer):
    x = x - x.mean(1, keepdims=True)
    scale = x.std((0, 1)).clip(0.025)
    f = np.asarray(x / scale, dtype=np.float64)
    t = y / y.sum(1, keepdims=True)

    def func(w):
        z = f @ w
        lp = z - logsumexp(z, axis=1, keepdims=True)
        v = -(lp * t).sum() / len(f) + regularizer * (w @ w) / 2
        g = np.einsum("nm,nmf->f", np.exp(lp) - t, f) / len(f) + regularizer * w
        return v, g

    out = minimize(
        func,
        np.zeros(f.shape[-1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 100},
    )
    return out.x / scale


def summarize(z, y):
    return {
        "hit": float(y[np.arange(len(y)), z.argmax(1)].mean()),
        "loss": float((logsumexp(z, axis=1) - (z * y).sum(1) / y.sum(1)).mean()),
    }


def arrays(cache, k):
    return np.load(cache / f"{k}_tree.npy", mmap_mode="r"), np.load(
        cache / f"{k}_meta.npz"
    )["y"]


@torch.no_grad()
def predict(model, x, device):
    return np.concatenate(
        [
            model(torch.tensor(x[i : i + 128], device=device)).cpu().numpy()
            for i in range(0, len(x), 128)
        ]
    )


def fit(args, kind, depth, width, seed, tx, ty, vx, vy):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TreePolicy(kind, width, depth).to(args.device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    best = float("inf")
    epochs = []
    checkpoint = args.out / f"{kind}_d{depth}_w{width}_s{seed}.pt"
    start = perf_counter()
    for ep in range(args.epochs):
        model.train()
        for group in opt.param_groups:
            group["lr"] = 0.0004 + 0.0016 * (1 + np.cos(np.pi * ep / args.epochs)) / 2
        for ix in np.array_split(rng.permutation(len(ty)), (len(ty) + 255) // 256):
            x = torch.tensor(tx[ix], device=args.device)
            y = torch.tensor(ty[ix], device=args.device).float()
            z = model(x)
            loss = -(F.log_softmax(z, 1) * y).sum(1).div(y.sum(1)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            opt.step()
        model.eval()
        met = summarize(predict(model, vx, args.device), vy)
        epochs.append(met)
        if met["loss"] < best:
            best = met["loss"]
            state = {k: q.detach().cpu() for k, q in model.state_dict().items()}
            torch.save(
                dict(
                    kind=kind,
                    depth=depth,
                    width=width,
                    seed=seed,
                    epoch=ep + 1,
                    state=state,
                ),
                checkpoint,
            )
        print(
            kind,
            depth,
            width,
            ep + 1,
            met,
            round(perf_counter() - start, 1),
            flush=True,
        )
    report = dict(
        kind=kind,
        depth=depth,
        width=width,
        seed=seed,
        epochs=epochs,
        train=len(ty),
        updates=args.epochs * ((len(ty) + 255) // 256),
        parameters=sum(q.numel() for q in model.parameters()),
        device=args.device,
    )
    checkpoint.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")


def cb(x, depth):
    k = {1: 5, 2: 10, 3: 18}[depth]
    return np.concatenate(
        [
            classical_features(torch.tensor(x[i : i + 160, ..., :k])).numpy()
            for i in range(0, len(x), 160)
        ]
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=7)
    p.add_argument("--width", type=int, default=20)
    p.add_argument("--limit", type=int, default=50000)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--seed", type=int, default=718)
    p.add_argument(
        "--kinds",
        nargs="+",
        default=["classical", "flat", "shared", "sorted_shared", "tree", "rewired"],
    )
    p.add_argument("--depths", nargs="+", type=int, default=[3])
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    a.out.mkdir(exist_ok=True, parents=True)
    tx, ty = arrays(a.cache, "train")
    vx, vy = arrays(a.cache, "validation")
    for kind, dep in itertools.product(a.kinds, a.depths):
        if kind == "classical":
            rng = np.random.default_rng(a.seed)
            ix = rng.choice(
                min(len(ty), a.limit), min(20000, len(ty), a.limit), replace=False
            )
            fx, fv = cb(tx[ix], dep), cb(vx, dep)
            trial = []
            for reg in (0.0001, 0.001, 0.01):
                w = tune_linear(fx, ty[ix], reg)
                score = summarize(fv @ w, vy)
                trial.append(dict(penalty=reg, w=w.tolist(), **score))
            (a.out / f"classical_d{dep}.json").write_text(
                json.dumps(
                    min(trial, key=lambda t: t["loss"])
                    | {"grid": [(t["penalty"], t["loss"]) for t in trial]},
                    indent=2,
                )
                + "\n"
            )
            print(kind, dep, min(t["loss"] for t in trial), flush=True)
        else:
            fit(a, kind, dep, a.width, a.seed, tx[: a.limit], ty[: a.limit], vx, vy)


if __name__ == "__main__":
    main()
