"""Train scalar search priorities from Bellman-descending sibling comparisons.

Each epoch samples one descending child and one non-descending child of each
eligible train parent. Both children must be in train. Pattern-database
features are available on the complete graph without joint distance labels.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
import time

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from train import FEATURES, HERE, WIDTH, cubie_features, metrics


def profiles(graph):
    pdb = np.stack([graph["corner_distance"], graph["edge_distance"]], axis=1)
    children = graph["children"]
    next_pdb = pdb[children]
    return profile_rows(pdb, next_pdb, np.arange(len(pdb)) == 0)


def profile_rows(pdb, next_pdb, goals):
    """Encode the two projections for any batch, with no joint-state labels."""
    lower = pdb.max(1)
    # Bellman backup of the consistent max-PDB bound. The goal is absorbing
    # for distance computation even though the puzzle has outgoing actions.
    backed_up = 1 + next_pdb.max(2).min(1)
    backed_up[goals] = 0
    if np.any(backed_up < lower):
        raise ValueError("inconsistent pattern database")
    context = np.column_stack((pdb, next_pdb.reshape(len(pdb), -1),
                               next_pdb.max(2), backed_up))
    return torch.from_numpy(context.astype(np.float32) / 4), backed_up


class ProfileValue(nn.Module):
    def __init__(self, inputs, graph, messages=True):
        super().__init__()
        self.graph = graph
        self.messages = messages
        if graph:
            self.embed = nn.Linear(FEATURES, WIDTH)
            self.layers = nn.ModuleList(nn.Linear(3 * WIDTH, WIDTH) for _ in range(2))
        self.head = nn.Sequential(nn.Linear(inputs + (WIDTH if graph else 0), 64),
                                  nn.ReLU(), nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, nodes, profile):
        if self.graph:
            h = self.embed(nodes).relu()
            for layer in self.layers:
                left = h.roll(1, 1) if self.messages else h
                right = h.roll(-1, 1) if self.messages else h
                h = h + layer(torch.cat((h, left, right), dim=2)).relu()
            profile = torch.cat((profile, h.mean(1)), dim=1)
        return self.head(profile).squeeze(1)


class FlatCubieProfile(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.head = nn.Sequential(nn.Linear(8 * FEATURES + inputs, 47), nn.ReLU(),
                                  nn.Linear(47, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, nodes, profile):
        return self.head(torch.cat((nodes.flatten(1), profile), dim=1)).squeeze(1)


class Decisions:
    def __init__(self, parents, children, distance, restrict):
        self.children = children[parents]
        allowed = np.ones(distance.shape, dtype=bool)
        if restrict:
            allowed[:] = False
            allowed[parents] = True
        self.mask = allowed[self.children]
        self.good = (distance[self.children] < distance[parents, None]) & self.mask
        self.bad = ~self.good & self.mask
        self.comparable = self.good.any(1) & self.bad.any(1)

    def sample(self, rng):
        idx = np.flatnonzero(self.comparable)
        rng.shuffle(idx)
        shape = self.good[idx].shape
        good = (rng.random(shape) * self.good[idx]).argmax(1)
        bad = (rng.random(shape) * self.bad[idx]).argmax(1)
        return torch.from_numpy(self.children[idx, good].astype(np.int64)), torch.from_numpy(
            self.children[idx, bad].astype(np.int64))

    def score(self, value):
        # Only evaluate parents with an available descending move under this
        # split. Include trivial all-descending choices, report their count.
        eligible = self.good.any(1)
        child_scores = np.where(self.mask[eligible], value[self.children[eligible]], np.inf)
        best = child_scores == child_scores.min(1, keepdims=True)
        correct = (best & self.good[eligible]).sum(1) / best.sum(1)
        return dict(top1=float(correct.mean()), eligible=int(eligible.sum()),
                    comparable=int(self.comparable.sum()),
                    random_top1=float((self.good[eligible].sum(1) / self.mask[eligible].sum(1)).mean()))


@torch.no_grad()
def predict(model, nodes, profile):
    model.eval()
    return torch.cat([model(x, f) for x, f in zip(nodes.split(1024), profile.split(1024))]).numpy()


def fit(kind, seed, nodes, profile, y, split, train_pairs, val_pairs, args):
    graph = kind != "rank_flat"
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 124)
    model = (FlatCubieProfile(profile.shape[1]) if kind == "rank_cubiemlp" else
             ProfileValue(profile.shape[1], graph, messages=kind != "rank_nomsg"))
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
    best, best_epoch = -np.inf, 0
    history = []
    train, val, _ = split
    for epoch in range(1, args.epochs + 1):
        model.train()
        if kind == "rank_mse":
            indices = torch.from_numpy(rng.permutation(train))
            for j in indices.split(args.batch):
                loss = F.mse_loss(model(nodes[j], profile[j]), torch.from_numpy(y[j].astype(np.float32)))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        else:
            good, bad = train_pairs.sample(rng)
            for a, b in zip(good.split(args.batch), bad.split(args.batch)):
                j = torch.cat((a, b))
                va, vb = model(nodes[j], profile[j]).chunk(2)
                loss = F.softplus(va - vb).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
        # All candidates that can affect validation are in val; some val
        # parents have no within-val descending choice and are uninformative.
        with torch.no_grad():
            v = np.zeros(len(y), dtype=np.float32)
            v[val] = predict(model, nodes[val], profile[val])
            v[0] = -np.inf
            success = val_pairs.score(v)["top1"]
        history.append(success)
        if success > best:
            best, best_epoch, state = success, epoch, deepcopy(model.state_dict())
    model.load_state_dict(state)
    raw = predict(model, nodes, profile)
    # Affine calibration on train only puts ranks in macro-action units and
    # preserves their order. The goal is identifiable by direct equality.
    slope, intercept = np.polyfit(raw[train], y[train], deg=1)
    if slope <= 0:
        raise ValueError("training scores are anticorrelated with distance")
    values = (slope * raw + intercept).astype(np.float32)
    values[0] = 0
    return values, state, dict(parameters=sum(p.numel() for p in model.parameters()), epoch=best_epoch,
                               val_top1=best, validation_history=history, calibration=[slope, intercept])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--threads", type=int, default=2)
    kinds = ("rank", "rank_mse", "rank_flat", "rank_nomsg", "rank_cubiemlp")
    parser.add_argument("--models", choices=kinds, nargs="+", default=kinds)
    parser.add_argument("--seeds", choices=(0, 1, 2), nargs="+", type=int, default=(0, 1, 2))
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    target = HERE / "cache/graph.npz"
    with np.load(target) as g:
        nodes = cubie_features(g["states"])
        profile, pdb1 = profiles(g)
        y, ch = g["distance"], g["children"]
    if np.any(pdb1 > y):
        raise ValueError("inadmissible one-step lookahead bound")
    n = len(y)
    order = np.random.default_rng(224).permutation(n)
    split = np.split(order, [int(.7 * n), int(.8 * n)])
    train, val, test = split
    train_pairs = Decisions(train, ch, y, True)
    val_pairs = Decisions(val, ch, y, True)
    test_closed = Decisions(test, ch, y, True)
    test_any = Decisions(test, ch, y, False)

    def test_scores(value):
        return dict(heldout_parents_and_children=test_closed.score(value),
                    heldout_parents_all_children=test_any.score(value),
                    regression=metrics(torch.from_numpy(value[test].astype(np.float32)),
                                       torch.from_numpy(y[test]).float()))

    runs = {}
    report = dict(protocol=dict(graph_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                                split_seed=224, epochs=args.epochs, batch=args.batch, threads=args.threads,
                                optimizer="AdamW(lr=0.002, weight_decay=0.0001)",
                                train_comparable=int(train_pairs.comparable.sum()),
                                validation="closed-validation top-1; earliest best epoch",
                                profile_width=int(profile.shape[1]), seeds=[0, 1, 2]),
                  one_step_pdb=test_scores(pdb1), runs=runs)
    values = dict(pdb1=pdb1.astype(np.float32))
    # Keep other completed fits when running one ablation.
    result_file = HERE / "results/ranking.json"
    prediction_file = HERE / "cache/ranking.npz"
    if result_file.exists() and prediction_file.exists():
        old = json.loads(result_file.read_text())
        if old["protocol"] != report["protocol"]:
            raise ValueError("existing ranking run uses different settings")
        with np.load(prediction_file) as existing:
            for key in old["runs"]:
                values[key] = existing[key]
        runs.update(old["runs"])
    for seed in args.seeds:
        for kind in args.models:
            start = time.perf_counter()
            key = f"{kind}_{seed}"
            v, state, record = fit(kind, seed, nodes, profile, y, split, train_pairs, val_pairs, args)
            record.update(seed=seed, test=test_scores(v), seconds=time.perf_counter() - start)
            runs[key], values[key] = record, v
            torch.save(state, HERE / f"cache/{key}.pt")
            with (HERE / "cache/ranking.partial.npz").open("wb") as handle:
                np.savez_compressed(handle, **values)
            (HERE / "cache/ranking.partial.npz").replace(HERE / "cache/ranking.npz")
            (HERE / "results/ranking.json").write_text(json.dumps(report, indent=2) + "\n")
            print(key, record["test"]["heldout_parents_all_children"]["top1"],
                  round(record["seconds"], 1), flush=True)


if __name__ == "__main__":
    main()
