"""Fit goal-distance models and compare 24-way goal selection on identical scrambled boards."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
import joblib
from goals import HERE, ROOT, layout
from train import Model, inputs, base_score
from evaluate import bound_interval


def frozen_scores(x, kind):
    model = Model(kind)
    checkpoint = torch.load(
        ROOT / f"cross_transfer/results/{kind}.pt",
        weights_only=True,
        map_location="cpu",
    )
    model.load_state_dict(checkpoint["state"])
    model.eval()
    flat = x.reshape(-1, 19, 15)
    with torch.inference_mode():
        p = torch.cat(
            [
                model(torch.from_numpy(u.astype(np.float32)))
                for u in np.array_split(flat, (len(flat) + 255) // 256)
            ]
        ).numpy()
    order = np.sort(p, axis=1)
    centered = p - p.max(1, keepdims=True)
    prob = np.exp(centered)
    prob /= prob.sum(1, keepdims=True)
    top = p.argmax(1)
    h = flat[np.arange(len(flat)), top].astype(np.float32)
    vals = np.column_stack(
        [
            order[:, -1],
            order[:, -2],
            order[:, -4],
            order.mean(1),
            order.std(1),
            -(prob * np.log(prob.clip(1e-30))).sum(1),
            h.max(1),
            h.mean(1),
            h.std(1),
        ]
    )
    return vals.reshape(*x.shape[:2], -1)


def geom_features(x):
    geo = layout(x)
    # Full raw distances, plus symmetric summaries. A tree may learn arbitrary lookup differences.
    return np.concatenate([geo, x.reshape(*x.shape[:2], -1)], axis=-1).astype("float32")


def fit_tree(a, y, b, v, output):
    best = float("inf")
    curve = []
    for leaves in (15, 31):
        reg = HistGradientBoostingRegressor(
            max_iter=80,
            learning_rate=0.12,
            min_samples_leaf=40,
            max_leaf_nodes=leaves,
            early_stopping=False,
            warm_start=True,
            l2_regularization=2,
            random_state=233,
        )
        for it in (80, 200):
            reg.set_params(max_iter=it)
            reg.fit(a.reshape(-1, a.shape[-1]), y.ravel())
            val = reg.predict(b.reshape(-1, b.shape[-1])).reshape(v.shape)
            chosen = val.argmin(1)
            regret = (v[np.arange(len(val)), chosen].astype(float) - v.min(1)).mean()
            mse = ((v - val) ** 2).mean()
            curve.append(
                dict(leaves=leaves, iterations=it, regret=float(regret), mse=float(mse))
            )
            if mse < best:
                best = mse
                joblib.dump(reg, output, compress=3)
    return joblib.load(output), curve


def digits(x):
    return tuple(torch.as_tensor(x[k]) for k in ("x", "d"))


class GoalNet(nn.Module):
    def __init__(self, kind, width, depth):
        super().__init__()
        self.kind = kind
        if kind == "flat":
            self.net = nn.Sequential(
                nn.Linear(285, 4 * width),
                nn.LayerNorm(4 * width),
                nn.SiLU(),
                nn.Linear(4 * width, 2 * width),
                nn.SiLU(),
                nn.Linear(2 * width, 1),
            )
        elif kind == "shared":
            self.net = nn.Sequential(
                nn.Linear(45, 2 * width),
                nn.LayerNorm(2 * width),
                nn.SiLU(),
                nn.Linear(2 * width, width),
                nn.SiLU(),
            )
            self.head = nn.Sequential(
                nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, 1)
            )
        else:
            base = Model("typed_rewired" if kind == "rewired" else "typed_graph")
            self.register_buffer("adj", base.adj)
            self.register_buffer("ident", torch.eye(15))
            # Distances for the present cubie pattern plus all its reachable successor patterns.
            self.enc = nn.Sequential(
                nn.Linear(34, width), nn.LayerNorm(width), nn.SiLU()
            )
            self.msg = nn.ModuleList(
                [
                    nn.Sequential(
                        nn.Linear(5 * width, width), nn.SiLU(), nn.Linear(width, width)
                    )
                    for _ in range(depth)
                ]
            )
            self.head = nn.Sequential(
                nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, 1)
            )

    def forward(self, x):
        x = x.float()
        baseline = x[:, 18].amax(1)
        z = (x - 5) / 2
        if self.kind == "flat":
            return baseline + self.net(z.flatten(1)).squeeze(-1)
        if self.kind == "shared":
            h = self.net(inputs(x).flatten(2))
        else:
            h = self.enc(
                torch.cat([z.transpose(1, 2), self.ident.expand(len(x), 15, 15)], -1)
            )
            for layer in self.msg:
                h = h + layer(torch.cat([h, *[a @ h for a in self.adj]], -1))
        return baseline + self.head(
            torch.cat([h.amax(1), h.mean(1), h.amin(1)], -1)
        ).squeeze(-1)


def fit_net(kind, width, depth, train, valid, seed, out, epochs, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = GoalNet(kind, width, depth).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002, weight_decay=0.01)
    x, y = (
        torch.as_tensor(
            train[k].reshape((-1, 19, 15) if k == "x" else (-1,)), device=device
        )
        for k in ("x", "d")
    )
    vx = torch.as_tensor(valid["x"].reshape(-1, 19, 15), device=device)
    best = np.inf
    curve = []
    for ep in range(epochs):
        ids = rng.permutation(len(x))
        for ix in np.array_split(ids, (len(x) + 511) // 512):
            opt.zero_grad(set_to_none=True)
            pred = net(x[ix])
            loss = F.mse_loss(pred, y[ix].float())
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 3)
            opt.step()
        if ep + 1 in (int(0.6 * epochs), int(0.85 * epochs)):
            for g in opt.param_groups:
                g["lr"] *= 0.5
        with torch.inference_mode():
            val = (
                torch.cat([net(g).cpu() for g in vx.split(512)]).numpy().reshape(-1, 24)
            )
        actual = valid["d"]
        mse = float(((val - actual) ** 2).mean())
        regret = float(
            (
                actual[np.arange(len(val)), val.argmin(1)].astype(float) - actual.min(1)
            ).mean()
        )
        curve.append(dict(epoch=ep + 1, mse=mse, regret=regret))
        if mse < best:
            best = mse
            torch.save(
                dict(
                    kind=kind,
                    width=width,
                    depth=depth,
                    seed=seed,
                    params={k: v.detach().cpu() for k, v in net.state_dict().items()},
                ),
                out,
            )
    return dict(
        width=width,
        depth=depth,
        seed=seed,
        best_mse=best,
        curve=curve,
        parameters=sum(p.numel() for p in net.parameters()),
    )


@torch.inference_mode()
def predict_net(path, x):
    c = torch.load(path, map_location="cpu", weights_only=True)
    net = GoalNet(c["kind"], c["width"], c["depth"])
    net.load_state_dict(c["params"])
    xx = torch.from_numpy(x.reshape(-1, 19, 15))
    return torch.cat([net(g) for g in xx.split(384)]).numpy().reshape(-1, 24)


def main(a):
    torch.set_num_threads(2)
    a.out.mkdir(exist_ok=True, parents=True)
    train, valid, test, official = [
        dict(np.load(a.cache / f"{k}.npz"))
        for k in ("train", "validation", "large", "official")
    ]
    sets = [train, valid, test, official]
    if a.mode == "tree":
        raw = [geom_features(d["x"]) for d in sets]
        for k in (
            "classical",
            "flat_mlp",
            "shared_mlp",
            "typed_graph",
            "typed_rewired",
        ):
            xx = (
                raw
                if k == "classical"
                else [
                    np.concatenate([g, frozen_scores(d["x"], k)], -1)
                    for d, g in zip(sets, raw)
                ]
            )
            model, stats = fit_tree(
                xx[0], train["d"], xx[1], valid["d"], a.out / f"{k}.joblib"
            )
            preds = [
                model.predict(t.reshape(-1, t.shape[-1])).reshape(-1, 24)
                for t in xx[1:]
            ]
            np.savez_compressed(
                a.out / f"choice-{k}.npz",
                validation=preds[0],
                large=preds[1],
                official=preds[2],
            )
            (a.out / f"fit-{k}.json").write_text(json.dumps(stats, indent=2) + "\n")
            print(k, stats[-1], flush=True)
    else:
        for kind, width, depth in [c.split(":") for c in a.configs]:
            code = f"{kind}-{width}-{depth}"
            path = a.out / f"{code}.pt"
            rec = fit_net(
                kind,
                int(width),
                int(depth),
                train,
                valid,
                913,
                path,
                a.epochs,
                a.device,
            )
            preds = [predict_net(path, d["x"]) for d in sets[1:]]
            np.savez_compressed(
                a.out / f"choice-{code}.npz",
                validation=preds[0],
                large=preds[1],
                official=preds[2],
            )
            (a.out / f"fit-{code}.json").write_text(json.dumps(rec, indent=2) + "\n")
            print(code, rec["best_mse"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", default=HERE / "results", type=Path)
    p.add_argument("--mode", choices=["net", "tree"], default="net")
    p.add_argument("--epochs", type=int, default=18)
    p.add_argument(
        "--configs",
        nargs="+",
        default=[
            "flat:32:1",
            "shared:32:1",
            "graph:16:1",
            "graph:32:2",
            "rewired:32:2",
        ],
    )
    p.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    with threadpool_limits(limits=2):
        main(p.parse_args())
