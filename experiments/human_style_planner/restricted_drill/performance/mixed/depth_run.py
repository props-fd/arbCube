"""GPU training on a balanced mix of original and deeper exact boards."""

import argparse, json, time
from pathlib import Path
import torch
from torch.nn import functional as F
import numpy as np
from depth_model import DepthNetwork


def load(data, kind, dev):
    z = np.load(data / (kind + ".npz"))
    return tuple(torch.as_tensor(z[k], device=dev) for k in ("x", "y", "d"))


def fit(args):
    root = args.data
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    dev = torch.device(args.device)
    torch.set_num_threads(3)
    training = [load(root, d + "_train", dev) for d in ("near", "far")]
    validation = [load(root, d + "_validation", dev) for d in ("near", "far")]
    for kind in args.models:
        start = time.monotonic()
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        net = DepthNetwork(kind).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0025, weight_decay=0.002)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=args.epochs, eta_min=0.00018
        )
        logs = []
        best = float("inf")
        steps = 0
        evidence = {}

        def evaluate(data):
            x, y, d = data
            chunks = []
            with torch.inference_mode():
                for xx in x.split(512):
                    chunks.append(net(xx)[0].cpu())
            s = torch.cat(chunks)
            lab = y.cpu().float()
            target = lab / lab.sum(-1, keepdim=True)
            return (
                float(-(target * s.log_softmax(-1)).sum(-1).mean()),
                float(lab.gather(1, s.argmax(1)[:, None]).mean()),
                s.numpy(),
            )

        for epoch in range(args.epochs):
            net.train()
            counts = [len(t[0]) for t in training]
            half = max(counts)
            order = []
            for n in counts:
                if n < half:
                    order.append(
                        np.concatenate(
                            (rng.permutation(n), rng.choice(n, half - n, replace=True))
                        )
                    )
                else:
                    order.append(rng.permutation(n))
            for i in range(0, half, args.batch // 2):
                x, y, d = [
                    torch.cat(
                        [
                            t[k][idx[i : i + args.batch // 2]]
                            for t, idx in zip(training, order)
                        ]
                    )
                    for k in range(3)
                ]
                y = y.float()
                d = d.long()
                scores, z = net(x)
                loss = (
                    -((y / y.sum(-1, keepdim=True)) * scores.log_softmax(-1))
                    .sum(-1)
                    .mean()
                )
                # A neighbor of a state at distance d has distance d-1, d, or d+1.
                # A non-optimal neighbor is known to lie in the last two classes.
                lp = z.log_softmax(-1)
                positions = d[:, None, None].expand(-1, 6, 1)
                exact = lp.gather(-1, (positions - 1)).squeeze(-1)
                otherwise = torch.logaddexp(
                    lp.gather(-1, positions).squeeze(-1),
                    lp.gather(-1, positions + 1).squeeze(-1),
                )
                valid = x[:, :, 0, 0] != 255
                aux = torch.where(y.bool(), exact, otherwise)[valid].mean()
                loss = loss - args.aux * aux
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 3)
                opt.step()
                steps += 1
                if steps == 1:
                    par = next(p for p in net.parameters() if p.grad is not None)
                    evidence = {
                        "gradient": str(par.grad.device),
                        "adam": str(opt.state[par]["exp_avg"].device),
                        "norm": float(par.grad.norm()),
                    }
            sched.step()
            net.eval()
            near, far = [evaluate(t)[:2] for t in validation]
            # The primary objective is the new harder distribution. The secondary
            # original panel is given one third of the validation selection weight.
            value = (near[0] + 2 * far[0]) / 3
            logs.append(
                {
                    "epoch": epoch + 1,
                    "near_val_ce": near[0],
                    "near_val_acc": near[1],
                    "far_val_ce": far[0],
                    "far_val_acc": far[1],
                    "selection": value,
                }
            )
            if value < best:
                best = value
                torch.save(
                    {
                        "kind": kind,
                        "seed": args.seed,
                        "params": {k: v.cpu() for k, v in net.state_dict().items()},
                    },
                    out / (kind + ".pt"),
                )
            print(
                kind,
                epoch + 1,
                near,
                far,
                round(time.monotonic() - start, 1),
                flush=True,
            )
        ck = torch.load(out / (kind + ".pt"), map_location=dev, weights_only=True)
        net.load_state_dict(ck["params"])
        stats = {
            "curves": logs,
            "hardware": torch.cuda.get_device_name(0)
            if dev.type == "cuda"
            else str(dev),
            "steps": steps,
            "seed": args.seed,
            "optimizer_evidence": evidence,
            "params": sum(p.numel() for p in net.parameters()),
            "aux_weight": args.aux,
        }
        for fold in ("near", "far"):
            ce, acc, s = evaluate(load(root, fold + "_test", dev))
            stats[fold + "_test"] = {"ce": ce, "acc": acc}
            np.save(out / (kind + "_" + fold + ".npy"), s)
        (out / (kind + ".json")).write_text(json.dumps(stats, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("curriculum"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda")
    p.add_argument("--models", nargs="+", default=["graph", "shared", "rewired"])
    p.add_argument("--seed", type=int, default=8141)
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument("--batch", type=int, default=768)
    p.add_argument("--aux", type=float, default=0.25)
    fit(p.parse_args())
