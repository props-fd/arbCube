"""Train and compare the mixed-pattern move graph with its matched neural controls."""

from pathlib import Path
import argparse, json, time
import numpy as np
import torch
from model import Policy


def load(root, split, device, limit=None):
    z = np.load(root / f"{split}.npz")
    n = len(z["board"]) if limit is None else min(limit, len(z["board"]))
    x = np.concatenate((z["x"][: n * 4], z["base"][: n * 4]), -1)
    y = z["y"][:n].reshape(-1, 6)
    return torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)


def metrics(scores, y):
    chosen = scores.argmax(1)
    acc = y.gather(1, chosen[:, None]).float().mean().item()
    tar = y.float() / y.sum(1, keepdim=True)
    ce = -(tar * scores.log_softmax(1)).sum(1).mean().item()
    return acc, ce


def main(args):
    torch.set_num_threads(3)
    if args.device == "cuda":
        print("NVIDIA", torch.cuda.get_device_name(0), torch.version.cuda, flush=True)
    tr = load(args.data, "train", args.device, args.limit)
    va = load(args.data, "validation", args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng
    for kind in args.models:
        g = rng(args.seed)
        torch.manual_seed(args.seed)
        start = time.monotonic()
        net = Policy(kind, args.width).to(args.device)
        op = torch.optim.AdamW(net.parameters(), lr=0.0025)
        best = 1e9
        recs = []
        ck = args.out / f"{kind}.pt"
        for e in range(args.epochs):
            net.train()
            for idx in np.array_split(
                g.permutation(len(tr[0])), (len(tr[0]) + args.batch - 1) // args.batch
            ):
                x, y = tr[0][idx], tr[1][idx].float()
                scores = net(x)
                loss = (
                    -((y / y.sum(1, keepdim=True)) * scores.log_softmax(1))
                    .sum(1)
                    .mean()
                )
                op.zero_grad(set_to_none=True)
                loss.backward()
                if e == 0 and not recs and args.device == "cuda" and idx[0] == 0:
                    assert next(net.parameters()).grad.is_cuda
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.5)
                op.step()
            if e + 1 in (
                max(3, int(args.epochs * 0.65)),
                max(4, int(args.epochs * 0.85)),
            ):
                for p in op.param_groups:
                    p["lr"] *= 0.4
            with torch.inference_mode():
                acc, ce = metrics(
                    torch.cat([net(chunk) for chunk in va[0].split(512)]), va[1]
                )
            recs.append((acc, ce))
            if ce < best:
                best = ce
                torch.save(
                    {
                        "state": {k: v.cpu() for k, v in net.state_dict().items()},
                        "kind": kind,
                        "width": args.width,
                    },
                    ck,
                )
            print(kind, e + 1, acc, ce, round(time.monotonic() - start, 1), flush=True)
        result = {
            "kind": kind,
            "seed": args.seed,
            "curves": recs,
            "parameters": sum(p.numel() for p in net.parameters()),
            "device": str(next(net.parameters()).device),
            "gradient_device": str(next(net.parameters()).grad.device),
            "steps": args.epochs * ((len(tr[0]) + args.batch - 1) // args.batch),
            "optimizer_device": str(next(iter(op.state.values()))["exp_avg"].device),
            "hardware": torch.cuda.get_device_name(0)
            if args.device == "cuda"
            else str(args.device),
        }
        if args.test:
            x, y = load(args.data, "test", args.device)
            net.load_state_dict(
                torch.load(ck, map_location=args.device, weights_only=True)["state"]
            )
            with torch.inference_mode():
                scores = torch.cat([net(c) for c in x.split(512)])
                ts, ce = metrics(scores, y)
            np.save(args.out / f"{kind}_scores.npy", scores.cpu().numpy())
            result.update(test_accuracy=ts, test_ce=ce)
        (args.out / f"{kind}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data2"))
    p.add_argument("--out", type=Path, default=Path("results"))
    p.add_argument("--device", default="cpu")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--models", nargs="+", default=["graph", "shared", "rewired"])
    p.add_argument("--batch", type=int, default=512)
    p.add_argument("--seed", type=int, default=5931)
    p.add_argument("--width", type=int, default=48)
    p.add_argument("--limit", type=int)
    p.add_argument("--test", action="store_true")
    main(p.parse_args())
