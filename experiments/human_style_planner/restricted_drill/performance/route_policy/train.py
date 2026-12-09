"""Fit the four-rotation value model to certified costs for every legal first action."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from torch.nn import functional as F


def fit(args):
    sys.path.insert(0, str(args.macro.resolve()))
    from train_macro import MacroNet

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    if args.kind == "shared" and args.device != "cpu":
        raise ValueError("The non-graph comparator runs on CPU.")
    dev = torch.device(args.device)

    def read(name, fields):
        with np.load(args.data / (name + ".npz")) as z:
            return [torch.as_tensor(z[k], device=dev) for k in fields]

    x, g, y, c = read("train", ["x", "g", "y", "child"])
    g = g.long()
    panels = {n: read(n, ["x", "g", "y"]) for n in ["validation", "hard_val"]}
    net = MacroNet(args.kind, args.width).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.0005)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, args.epochs, eta_min=0.00018
    )
    rng = np.random.default_rng(args.seed)
    best = float("inf")
    history = []
    evidence = {}
    steps = 0
    args.out.mkdir(exist_ok=True, parents=True)

    def labels(z):
        z = z.float()
        return z / z.sum(1, keepdim=True)

    def assess(data):
        xx, gg, yy = data
        chunks = []
        with torch.inference_mode():
            for a, b in zip(xx.split(512), gg.split(512)):
                q, _ = net(a, b.long())
                chunks.append(q.cpu())
        z = torch.cat(chunks)
        yy = yy.cpu()
        return [
            float(-(labels(yy) * z.log_softmax(1)).sum(1).mean()),
            float(yy.gather(1, z.argmax(1)[:, None]).float().mean()),
        ]

    for e in range(args.epochs):
        net.train()
        for ix in np.array_split(rng.permutation(len(x)), int(np.ceil(len(x) / 384))):
            idx = torch.as_tensor(ix, device=dev)
            q, est = net(x[idx], g[idx])
            yy = y[idx]
            cost = c[idx].float() + 1
            valid = cost < 255
            ce = -(labels(yy) * q.log_softmax(1)).sum(1).mean()
            reg = F.smooth_l1_loss(est[valid], cost[valid])
            loss = ce + 0.45 * reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
            opt.step()
            steps += 1
            if steps == 1:
                p = next(p for p in net.parameters() if p.grad is not None)
                evidence = {
                    "gradient": str(p.grad.device),
                    "adam_moment": str(opt.state[p]["exp_avg"].device),
                    "gradient_norm": float(p.grad.norm().item()),
                }
        sched.step()
        net.eval()
        m = {k: assess(v) for k, v in panels.items()}
        val = (m["validation"][0] + m["hard_val"][0]) / 2
        history.append(m)
        print(e + 1, m, flush=True)
        if val < best:
            best = val
            torch.save(
                {
                    "state": {k: v.detach().cpu() for k, v in net.state_dict().items()},
                    "kind": args.kind,
                    "width": args.width,
                    "epoch": e + 1,
                },
                args.out / (args.kind + ".pt"),
            )
    (args.out / (args.kind + ".json")).write_text(
        json.dumps(
            {
                "steps": steps,
                "history": history,
                "device": str(dev),
                "seed": args.seed,
                "optimizer_evidence": evidence,
                "weight_count": sum(p.numel() for p in net.parameters()),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["data", "macro", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--kind", choices=["graph", "rewired", "shared"], required=True)
    p.add_argument("--device", required=True)
    p.add_argument("--epochs", type=int, default=14)
    p.add_argument("--seed", type=int, default=34591)
    p.add_argument("--width", type=int, default=24)
    fit(p.parse_args())
