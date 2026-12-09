"""Train on inverse-walk moves that can commute to the end of the scramble."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from pose import FrameGraph, MoveGraphNet

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]


def engine(root):
    sys.path.insert(0, str(root / "experiments/dimension_transfer/solutions"))
    from puzzle import load_engine

    return load_engine(root / "cubetransfer.zip")


def key(s):
    return hashlib.sha256(s.astype("uint8").tobytes()).hexdigest()


def sample_data(cube, count, seed, excluded):
    rng = np.random.default_rng([seed, cube.d])
    p = cube.perm
    commute = np.array([np.all(a[p] == p[:, a], axis=1) for a in p])
    states, labels = [], []
    while len(states) < count:
        h, m = cube.walks(96, 14, rng)
        for i, depth in enumerate(rng.integers(2, 15, len(h))):
            s = h[i, depth - 1].astype("uint8")
            k = key(s)
            if k in excluded or cube.is_solved(s):
                continue
            excluded.add(k)
            good = np.zeros(cube.M, dtype="float32")
            suffix = np.ones(cube.M, dtype=bool)
            for move in m[i, :depth][::-1]:
                if suffix[move]:
                    good[cube.inv[move]] = 1
                suffix &= commute[move]
            states.append(s)
            labels.append(good / good.sum())
            if len(states) == count:
                break
    return np.stack(states), torch.from_numpy(np.stack(labels))


def train(root):
    Cube = engine(root)
    torch.set_num_threads(1)
    log = {}
    for d in (3, 4):
        cube = Cube("3" * d)
        graph = FrameGraph(cube)
        excluded = set()
        s, y = sample_data(cube, 8192, 49301, excluded)
        vs, vy = sample_data(cube, 1024, 288492, excluded)
        digest_file = HERE / "results" / f"fitting_ids_{d}d.txt"
        digest_file.write_text("\n".join(sorted(excluded)) + "\n")
        x = torch.from_numpy(np.concatenate([graph.signatures(z) for z in np.array_split(s, 256)]))
        vx = torch.from_numpy(np.concatenate([graph.signatures(z) for z in np.array_split(vs, 32)]))
        for kind in ("node", "graph"):
            torch.manual_seed(19)
            model = MoveGraphNet(kind)
            opt = torch.optim.AdamW(model.parameters(), lr=0.006)
            best = float("inf")
            for epoch in range(24):
                for ix in torch.randperm(len(y)).split(128):
                    opt.zero_grad()
                    loss = -(model(x[ix]).log_softmax(-1) * y[ix]).sum(-1).mean()
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    val = -(model(vx).log_softmax(-1) * vy).sum(-1).mean().item()
                if val < best:
                    best = val
                    torch.save(model.state_dict(), HERE / "results" / f"{d}d_{kind}.pt")
            log[f"{d}d_{kind}"] = float(best)
            print(d, kind, best, flush=True)
    (HERE / "results/train.json").write_text(json.dumps(log, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=ROOT)
    train(p.parse_args().repo.resolve())
