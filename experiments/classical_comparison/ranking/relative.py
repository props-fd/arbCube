"""Use dimension-free relative classical costs to transfer a 3D search-graph model."""

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

from features import Featurizer
from scores import SearchGNN, target_loss, score1
from transfer import dataset3

HERE = Path(__file__).resolve().parent


def relative(x, y, z):
    # Compare states in the same rooted action neighborhood in the same coordinates.
    lo = z.min((1, 2))
    hi = z.max((1, 2))
    center = lo
    scale = np.maximum(hi - lo, 1)

    # Relative to the best of all second-step costs plus absolute bounded heuristics.
    def make(v, axis):
        base = (v - center.reshape(axis)) / scale.reshape(axis)
        return base.astype("float32")

    return make(x, (len(x), -1)), make(y, (len(x), 1, -1)), make(z, (len(x), 1, 1, -1))


def data(cube, states):
    engine = Featurizer(cube)
    batches = []
    for i in range(0, len(states), 16):
        vals = [a[..., :5].astype("float32") for a in engine(states[i : i + 16])]
        batches.append(relative(*vals))
    return tuple(np.concatenate(v) for v in zip(*batches))


def evaluate(repo):
    sys.path.insert(0, str(repo / "experiments/dimension_transfer/solutions"))
    from puzzle import load_engine

    Cube = load_engine(repo / "cubetransfer.zip")
    torch.set_num_threads(1)
    source = Cube("333")
    target = Cube("3333")
    train3, y3, split = dataset3(source)
    test = np.load(HERE / "results/cases.npz")
    ix = test["split"] == "test"
    raw3 = data(source, train3)
    raw4 = data(target, test["states"][ix])
    train, val = np.flatnonzero(split == "train"), np.flatnonzero(split == "validation")
    yy = torch.from_numpy(y3.astype("float32"))
    yy /= yy.sum(1, keepdim=True)

    def mask(c):
        return torch.from_numpy(np.arange(c.M)[None, :] != c.inv[:, None])

    m3, m4 = mask(source), mask(target)
    best = 1e10
    seed = 94501
    torch.manual_seed(seed)
    model = SearchGNN(5)
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025)

    def inputs(raw, i):
        return tuple(torch.from_numpy(a[i]) for a in raw)

    for epoch in range(32):
        model.train()
        for i in np.array_split(rng.permutation(train), int(np.ceil(len(train) / 48))):
            p = model(*inputs(raw3, i), m3)
            loss = target_loss(p, yy[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            l = target_loss(
                torch.cat([model(*inputs(raw3, i), m3) for i in np.array_split(val, 12)]), yy[val]
            ).item()
        if l < best:
            best = l
            ep = epoch
            torch.save(model.state_dict(), HERE / "results/relative_source3.pt")
    model.load_state_dict(torch.load(HERE / "results/relative_source3.pt", weights_only=True))
    with torch.no_grad():
        scores = torch.cat(
            [model(*inputs(raw4, i), m4) for i in np.array_split(np.arange(ix.sum()), 96)]
        ).numpy()
    acc = score1(scores, test["good"][ix])
    np.savez_compressed(HERE / "results/relative_accuracy.npz", relative_source3=acc)
    print("relative_source3", ep, best, acc.mean(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, default=HERE.parents[2])
    evaluate(p.parse_args().repo.resolve())
