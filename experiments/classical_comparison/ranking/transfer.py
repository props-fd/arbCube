"""Source-only 3D search-graph model and fixed-feature nongraph controls."""

import argparse
from pathlib import Path
import sys
import tempfile
import numpy as np
import torch
from torch import nn

from features import Featurizer
from scores import SearchGNN, target_loss, score1
from oracle import Oracle


HERE = Path(__file__).resolve().parent


def dataset3(cube):
    oracle = Oracle(cube)
    seen = set()
    data = []
    for split, count in [("train", 1024), ("validation", 256)]:
        for d in (4, 5, 6):
            rng = np.random.default_rng([492015, d, split == "validation"])
            done = 0
            while done < count:
                states, _ = cube.walks(64, d, rng)
                for x in states[:, -1]:
                    state = np.ascontiguousarray(x, np.uint8)
                    key = state.tobytes()
                    if key in seen:
                        continue
                    distance, good = oracle.label(state, d)
                    if distance != d:
                        continue
                    seen.add(key)
                    data.append((state, good, split))
                    done += 1
                    if done == count:
                        break
    return tuple(np.array(v) for v in zip(*data))


def descriptor(x, cube):
    """Dimension-neutral state statistics from every independent cubie pattern."""
    # Features are relative to the population of cubies/stickers. Collapse all
    # three-or-more-sticker pieces into one class shared by both puzzles.
    counts = np.bincount(cube.slot_of)
    blocks = np.split(x[..., 5:], np.arange(5, x.shape[-1] - 5, 5), axis=-1)
    merged = blocks[2].copy()
    for block in blocks[3:]:
        merged[..., :4] += block[..., :4]
        merged[..., 4] = np.maximum(merged[..., 4], block[..., 4])
    result = [
        x[..., :5].astype("float32")
        / np.array([1, len(counts), len(counts), len(counts), len(cube.solved)], np.float32)
    ]
    for group, block in zip(
        [counts == 1, counts == 2, counts >= 3], [blocks[0], blocks[1], merged]
    ):
        n = group.sum()
        denom = np.array([n, n, n, counts[group].sum(), 1], np.float32)
        result.append(block / denom)
    return np.concatenate(result, axis=-1).astype("float32")


def features(cube, states, mmap, dim):
    gen = Featurizer(cube)
    m = cube.M
    z0 = np.empty((len(states), 20), np.float32)
    z1 = np.empty((len(states), m, 20), np.float32)
    z2 = np.memmap(mmap / f"{dim}.bin", mode="w+", dtype=np.float32, shape=(len(states), m, m, 20))
    for i in range(0, len(states), 8):
        a, b, c = gen(states[i : i + 8])
        z0[i : i + 8], z1[i : i + 8], z2[i : i + 8] = (descriptor(v, cube) for v in (a, b, c))
    return z0, z1, z2


class LinearLookahead(nn.Module):
    """A learned linear heuristic backed up by max, plus one-step tie information."""

    def __init__(self, n):
        super().__init__()
        self.parent = nn.Linear(n, 1)
        self.leaf = nn.Linear(n, 1)

    def forward(self, cur, one, two, mask):
        vals = self.leaf(two).squeeze(-1).masked_fill(~mask, -1e8)
        return self.parent(one).squeeze(-1) + vals.max(-1).values


def run(repo, temp):
    sys.path.insert(0, str(repo / "experiments/dimension_transfer/solutions"))
    from puzzle import load_engine

    Cube = load_engine(repo / "cubetransfer.zip")
    cubes = {3: Cube("333"), 4: Cube("3333")}
    torch.set_num_threads(1)
    ds = np.load(HERE / "results/cases.npz")
    x3, y3, k3 = dataset3(cubes[3])
    raw = {3: features(cubes[3], x3, temp, 3), 4: features(cubes[4], ds["states"], temp, 4)}
    y = {3: y3, 4: ds["good"]}
    splits = {3: k3, 4: ds["split"]}
    target4 = np.flatnonzero(splits[4] == "test")
    masks = {
        d: torch.from_numpy(np.arange(c.M)[None, :] != c.inv[:, None]) for d, c in cubes.items()
    }
    all_models = {}
    for d, name, n_epoch, seed in [
        (3, "gnn_source3", 32, 94501),
        (4, "linear_lookahead", 50, 30021),
    ]:
        train = np.flatnonzero(splits[d] == "train")
        val = np.flatnonzero(splits[d] == "validation")
        mean = raw[d][1][train].mean((0, 1))
        scale = np.maximum(raw[d][1][train].std((0, 1)), 0.005)

        def get(ix, dim):
            return tuple(torch.from_numpy((a[ix] - mean) / scale) for a in raw[dim])

        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = SearchGNN(20) if d == 3 else LinearLookahead(20)
        opt = torch.optim.AdamW(model.parameters(), lr=0.0025 if d == 3 else 0.01)
        yy = torch.from_numpy(y[d].astype("float32"))
        yy /= yy.sum(1, keepdim=True)
        best = 1e6
        epoch_best = 0
        for epoch in range(n_epoch):
            model.train()
            for ix in np.array_split(rng.permutation(train), int(np.ceil(len(train) / 48))):
                v = model(*get(ix, d), masks[d])
                loss = target_loss(v, yy[ix])
                opt.zero_grad()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                scores = torch.cat([model(*get(ix, d), masks[d]) for ix in np.array_split(val, 16)])
            loss = target_loss(scores, yy[val]).item()
            if loss < best:
                epoch_best = epoch
                best = loss
                torch.save(
                    dict(
                        net=model.state_dict(),
                        mean=torch.from_numpy(mean),
                        scale=torch.from_numpy(scale),
                    ),
                    HERE / f"results/{name}.pt",
                )
        model.load_state_dict(torch.load(HERE / f"results/{name}.pt", weights_only=True)["net"])
        with torch.no_grad():
            out = torch.cat(
                [model(*get(ix, 4), masks[4]) for ix in np.array_split(target4, 96)]
            ).numpy()
            valout = torch.cat(
                [model(*get(ix, d), masks[d]) for ix in np.array_split(val, 32)]
            ).numpy()
        acc = score1(out, y[4][target4])
        all_models[name] = acc
        print(name, epoch_best, score1(valout, y[d][val]).mean(), acc.mean(), flush=True)
    np.savez_compressed(HERE / "results/transfer_metrics.npz", **all_models)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=HERE.parents[2])
    opt = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="arbcube-ranksource-") as t:
        run(opt.repo.resolve(), Path(t))
