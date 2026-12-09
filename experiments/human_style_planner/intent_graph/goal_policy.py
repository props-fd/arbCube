"""Learn the probability of a physical turn conditional on the intended corner–edge pair."""

import argparse
import copy
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from features import HERE, macro_graph, pair_distances
from fit import graph_arrays, block


def successor_table():
    distance, c_next, e_next = pair_distances()
    codes = np.arange(576)
    return (
        c_next[:, codes // 24] * 24 + e_next[:, codes % 24]
    ).T.copy(), distance.flatten()


class GoalPolicy(nn.Module):
    def __init__(self, family, width, drop, graph):
        super().__init__()
        self.family = family
        trigger, base, _ = graph_arrays(graph, family == "rewired")
        succ, distance = successor_table()
        self.register_buffer("transitions", trigger)
        self.register_buffer("succ", torch.as_tensor(succ, dtype=torch.long))
        self.register_buffer("info", base)
        self.register_buffer("dist", torch.as_tensor(distance, dtype=torch.float32) / 6)
        self.register_buffer("move", torch.eye(18))
        self.enc = block(base.shape[1], width, 0)
        self.msg = block(10 * width, width, 0)
        self.msg2 = block(10 * width, width, 0)
        extra = 36 + 4
        if family == "flat":
            self.head = nn.Sequential(
                block(19 * base.shape[1] + extra, 104, drop),
                block(104, 64, drop),
                nn.Linear(64, 18),
            )
        else:
            dims = 2 * base.shape[1] + 18 + extra + 4
            if family in ("graph", "rewired"):
                dims += 2 * width
            self.head = nn.Sequential(
                block(dims, 64, drop), block(64, 32, drop), nn.Linear(32, 1)
            )

    def forward(self, state, grip, slot):
        ns = self.succ[state]
        h1 = self.info[state]
        h2 = self.info[ns]
        extra = torch.cat(
            [F.one_hot(grip, 6).flatten(1), F.one_hot(slot, 4)], 1
        ).float()
        if self.family == "flat":
            return self.head(torch.cat([h1, h2.flatten(1), extra], 1))

        def tile(h):
            return h[:, None, :].expand(-1, 18, -1)

        flags = torch.stack(
            [
                self.dist[state][:, None].expand_as(ns),
                self.dist[ns],
                (state[:, None] // 24 != ns // 24),
                (state[:, None] % 24 != ns % 24),
            ],
            -1,
        ).float()
        data = [tile(h1), h2, tile(extra), self.move.expand(len(state), -1, -1), flags]
        if self.family in ("graph", "rewired"):
            h = self.enc(self.info)
            for fn in (self.msg, self.msg2):
                neighbor = h[self.transitions].reshape(576, 9, 3, -1).mean(2).flatten(1)
                h = h + fn(torch.cat([h, neighbor], -1))
            data += [tile(h[state]), h[ns]]
        return self.head(torch.cat(data, -1)).squeeze(-1)


def join(raw, data, step, split):
    rows = np.flatnonzero((data["split"] == split) & (data["step"] == step))
    ids_array, stage_array, slot_array = data["id"], data["stage"], data["slot"]
    ids = {
        (str(ids_array[i]), int(stage_array[i]), int(slot_array[i])): i for i in rows
    }
    assert len(rows) == len(ids)
    queries = np.flatnonzero((raw["split"] == split) & (raw["observed"] == 2))
    raw_ids, raw_stages = raw["id"], raw["stage"]
    inds = np.array(
        [
            [ids[str(raw_ids[i]), int(raw_stages[i]), slot] for slot in range(4)]
            for i in queries
        ]
    )
    return inds


def fit(args):
    data = np.load(args.actions)
    raw = np.load(args.data)
    graph = macro_graph()
    torch.set_num_threads(args.threads)
    dev = torch.device(args.device)
    inp = [
        torch.tensor(data[k], dtype=torch.long, device=dev)
        for k in ("state", "grip", "slot")
    ]
    y = torch.tensor(data["target"], device=dev)
    train = np.flatnonzero(data["split"] == 0)
    if args.fraction < 1.0:
        if args.fraction <= 0:
            raise ValueError("Training fraction must be positive.")
        solves = data["id"][train]
        ids = np.unique(solves)
        retained = np.random.default_rng(885).choice(
            ids, size=max(1, int(len(ids) * args.fraction)), replace=False
        )
        train = train[np.isin(solves, retained)]
    args.out.mkdir(exist_ok=True, parents=True)
    index = {s: [join(raw, data, t, s) for t in [0, 1]] for s in (1, 2)}
    val = index[1][0]
    labels = raw["label"][(raw["split"] == 1) & (raw["observed"] == 2)]
    val = np.concatenate([q[np.arange(len(q)), labels] for q in index[1]])
    out = args.out
    for family in args.arms:
        for seed in args.seeds:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            model = GoalPolicy(family, 20, 0.12, graph).to(dev)
            opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.01)
            best = np.inf
            curve = []

            def likelihood(ix):
                data_ix = ix.flatten()
                pred = []
                for start in range(0, len(data_ix), 384):
                    ii = data_ix[start : start + 384]
                    z = model(*(v[ii] for v in inp)).log_softmax(1)
                    pred.append(z[torch.arange(len(ii), device=dev), y[ii]])
                return torch.cat(pred).reshape(ix.shape)

            for ep in range(args.epochs):
                model.train()
                for ix in np.array_split(
                    rng.permutation(train), max(1, len(train) // 384)
                ):
                    model.zero_grad(set_to_none=True)
                    z = model(*(v[ix] for v in inp))
                    loss = F.cross_entropy(z, y[ix])
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), 3)
                    opt.step()
                if ep in (5, 9):
                    opt.param_groups[0]["lr"] *= 0.5
                model.eval()
                with torch.inference_mode():
                    score = float(-likelihood(val).mean())
                    curve.append(score)
                    if score < best:
                        best = score
                        best_ep = ep + 1
                        weights = copy.deepcopy(
                            {k: v.detach().cpu() for k, v in model.state_dict().items()}
                        )
            name = f"action_{family}_{seed}"
            torch.save({"family": family, "weights": weights}, out / (name + ".pt"))
            model.load_state_dict(weights)
            model.eval()
            with torch.inference_mode():
                for split, tag in [(1, "val"), (2, "test")]:
                    ls = [likelihood(q).cpu().numpy() for q in index[split]]
                    np.save(out / (name + "_" + tag + ".npy"), np.stack(ls, -1))
            info = dict(
                nll_curve=curve,
                best_epoch=best_ep,
                nll=best,
                rows=len(train),
                seed=seed,
                parameters=sum(
                    p.numel() for p in model.parameters() if p.grad is not None
                ),
                device=str(dev),
            )
            (out / (name + ".json")).write_text(json.dumps(info, indent=2) + "\n")
            print(name, round(best, 4), best_ep, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--actions", required=True, type=Path)
    p.add_argument("--arms", nargs="+", default=["graph", "shared", "flat", "rewired"])
    p.add_argument("--seeds", nargs="+", type=int, default=[51])
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument(
        "--fraction",
        type=float,
        default=1.0,
        help="Fraction of whole training solves to retain.",
    )
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", type=Path, default=HERE / "results")
    fit(p.parse_args())
