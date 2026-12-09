"""Supervise root-action scores with exact optimal action sets on a two-ply move graph."""

import argparse
import json
from pathlib import Path
import sys
import time
import tempfile

import numpy as np
import torch
from torch import nn

from features import Featurizer

HERE = Path(__file__).resolve().parent


class SearchGNN(nn.Module):
    """Shared leaf-state encoding, learned child-to-parent messages, then root-action logits."""

    def __init__(self, features, messages=True):
        super().__init__()
        self.encode = nn.Sequential(
            nn.Linear(features, 32), nn.LayerNorm(32), nn.SiLU(), nn.Linear(32, 24), nn.SiLU()
        )
        # Retain the serialized, unused scalar channel for the released checkpoint layout.
        self.child_logit = nn.Linear(24, 1)
        self.gate = nn.Linear(24, 3)
        self.mlp = nn.Sequential(
            nn.Linear(24 * (4 if messages else 1), 32), nn.SiLU(), nn.Linear(32, 1)
        )
        self.messages = messages

    def forward(self, current, children, leaves, allowed):
        b, m, _ = children.shape
        parent = self.encode(children)
        if not self.messages:
            return self.mlp(parent).squeeze(-1)
        h = self.encode(leaves)
        pool = self.gate(h).masked_fill(~allowed[None, :, :, None], -1e8).softmax(2)
        messages = torch.einsum("bmnk,bmnh->bmkh", pool, h).reshape(b, m, -1)
        return self.mlp(torch.cat((parent, messages), -1)).squeeze(-1)


def score1(scores, good):
    cutoff = scores.max(1, keepdims=True)
    tie = np.isclose(scores, cutoff, atol=1e-6, rtol=0)
    return (tie & good).sum(1) / tie.sum(1)


def target_loss(logits, target):
    # A uniform target over every optimal first move, label-invariant under exact ties.
    return -(logits.log_softmax(1) * target).sum(1).mean()


def run(repo, cache):
    sys.path.insert(0, str(repo / "experiments/dimension_transfer/solutions"))
    from puzzle import load_engine

    cube = load_engine(repo / "cubetransfer.zip")("3333")
    torch.set_num_threads(1)
    ds = np.load(HERE / "results/cases.npz")
    states, good, depth, split = [ds[k] for k in ("states", "good", "depth", "split")]
    r = HERE / "results"
    engine = Featurizer(cube)
    f = len(engine.desc)
    m = cube.M
    raw0 = np.empty((len(states), f), np.int16)
    raw1 = np.empty((len(states), m, f), np.int16)
    raw2 = np.memmap(cache, mode="w+", shape=(len(states), m, m, f), dtype=np.int16)
    tm = time.perf_counter()
    for i in range(0, len(states), 4):
        raw0[i : i + 4], raw1[i : i + 4], raw2[i : i + 4] = engine(states[i : i + 4])
    seconds = time.perf_counter() - tm
    print("features", seconds, flush=True)
    # Reverse moves are the only omitted second turn. Same-axis face-order pruning
    # can otherwise erase a valid optimal *first* move in an all-action ranking.
    allowed = np.arange(m)[None, :] != cube.inv[:, None]
    am = torch.from_numpy(allowed)
    train = np.flatnonzero(split == "train")
    val = np.flatnonzero(split == "validation")
    test = np.flatnonzero(split == "test")
    # All normalization is learned on the source (training) fold.
    mean = raw1[train].mean((0, 1)).astype("float32")
    scale = np.maximum(raw1[train].std((0, 1)), 1).astype("float32")

    def stack(ix, two):
        norm = lambda z: torch.from_numpy((z.astype(np.float32) - mean) / scale)
        return norm(raw0[ix]), norm(raw1[ix]), norm(raw2[ix]) if two else None

    target = torch.tensor(good, dtype=torch.float32)
    target /= target.sum(1, keepdim=True)
    metrics = {}
    names = {"max": 0, "sum": 1, "square": 2, "unsolved": 3, "stickers": 4}
    bases = {}
    for name, j in names.items():
        bases[name + "_1"] = -raw1[:, :, j].astype(np.int32)
        new = raw2[:, :, :, j].astype(np.int32)
        new[:, ~allowed] = 2**25
        bases[name + "_2"] = -new.min(2)
    # Compare the plain best leaf and classical one-turn tie breaker.
    for name in names:
        for look in (1, 2):
            a = bases[f"{name}_{look}"]
            metrics[f"{name}_{look}"] = score1(a, good)
        a = bases[name + "_2"] * 10000 + bases[name + "_1"]
        metrics[f"{name}_2_break"] = score1(a, good)
    # Lexicographic max with sum, and best sum with most-correct stickers on ties.
    for look in (1, 2):
        for name, j, k in [("max_sum", 0, 1), ("sum_stickers", 1, 4), ("square_sum", 2, 1)]:
            if look == 1:
                scores = -raw1[:, :, j].astype("int32") * 2000 - raw1[:, :, k]
            else:
                cost = raw2[:, :, :, j].astype("int32") * 2000 + raw2[:, :, :, k]
                cost[:, ~allowed] = 2**29
                scores = -cost.min(2)
            metrics[f"{name}_{look}"] = score1(scores, good)
    locked = max(metrics, key=lambda k: metrics[k][val].mean())
    print(
        "classical", locked, metrics[locked][val].mean(), metrics[locked][test].mean(), flush=True
    )
    chosen = {}
    testscores = {}
    logs = {}
    for messages, label, epochs in [(False, "one_ply_mlp", 35), (True, "search_gnn", 22)]:
        torch.manual_seed(9477)
        model = SearchGNN(f, messages)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.0018, weight_decay=0.003)
        rng = np.random.default_rng(9477)
        best = 1e20
        bs = 12 if messages else 64
        history = []
        for epoch in range(epochs):
            model.train()
            for ix in np.array_split(rng.permutation(train), int(np.ceil(len(train) / bs))):
                pred = model(*stack(ix, messages), am)
                loss = target_loss(pred, target[ix])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            model.eval()
            with torch.no_grad():
                pred = torch.cat(
                    [model(*stack(ix, messages), am) for ix in np.array_split(val, 24)]
                )
                loss = target_loss(pred, target[val]).item()
            history.append(loss)
            if loss < best:
                best = loss
                chosen[label] = epoch
                torch.save(
                    dict(
                        net=model.state_dict(), mean=torch.tensor(mean), scale=torch.tensor(scale)
                    ),
                    r / f"{label}.pt",
                )
        model.load_state_dict(torch.load(r / f"{label}.pt", weights_only=True)["net"])
        with torch.no_grad():
            scores = torch.cat(
                [
                    model(*stack(ix, messages), am)
                    for ix in np.array_split(np.arange(len(states)), 192)
                ]
            ).numpy()
        metrics[label] = score1(scores, good)
        testscores[label] = scores[test]
        logs[label] = history
        print(label, chosen[label], metrics[label][test].mean(), flush=True)

    np.savez_compressed(r / "test_scores.npz", **testscores)
    np.savez_compressed(r / "case_accuracy.npz", **{k: v[test] for k, v in metrics.items()})
    ss = {}
    for name, a in metrics.items():
        ss[name] = {
            "validation": float(a[val].mean()),
            "test": float(a[test].mean()),
            "by_depth": {str(d): float(a[test[depth[test] == d]].mean()) for d in (4, 5, 6)},
        }
    rng = np.random.default_rng(768231)

    def contrast(x, y):
        z = metrics[x][test] - metrics[y][test]
        b = np.stack(
            [rng.choice(z[depth[test] == d], (10000, 256), replace=True).mean(1) for d in (4, 5, 6)]
        ).mean(0)
        return dict(mean=float(z.mean()), ci95=np.quantile(b, [0.025, 0.975]).tolist())

    result = dict(
        best_classical=locked,
        cells=ss,
        comparisons={k: contrast("search_gnn", k) for k in (locked, "one_ply_mlp")},
        epochs=chosen,
        validation_loss=logs,
        feature_names=engine.desc,
        seconds_for_all_classical_features=seconds,
    )
    (r / "ranking.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, default=HERE.parents[2])
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="ranking4d-") as tmp:
        run(args.repo.resolve(), str(Path(tmp) / "features.dat"))
