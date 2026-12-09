"""Predict piece-specific pattern-table costs once, then solve using cheap lookup sums."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from torch import nn
from benchmark import CubieTables, load_modules
from perimeter3 import ball3


HERE = Path(__file__).resolve().parent


class RootFeatures:
    def __init__(self, cube, pdb):
        self.cube, self.pdb = cube, pdb
        self.pieces = np.concatenate([typ.slots for typ in pdb.types])
        self.type = np.array(
            [len(typ.positions[0]) for typ in pdb.types for _ in typ.slots]
        )
        c = cube.slots[self.pieces]
        self.static = (np.abs(c[:, None] - c).sum(-1) == 2).astype(np.float32)
        self.static /= np.maximum(1, self.static.sum(-1, keepdims=True))
        self.reverse = np.argsort(self.pieces)
        self.locations = []
        for typ in pdb.types:
            look = np.zeros(len(typ.keys), dtype=int)
            look[typ.order] = np.repeat(typ.slots, len(typ.keys) // len(typ.slots))
            self.locations.append(look)
        self.goal_col = cube.solved

    def extract(self, states):
        cfg = self.pdb.encode(states)
        pos = np.concatenate([look[q] for look, q in zip(self.locations, cfg)], axis=1)
        distances = np.concatenate(
            [typ.dist[typ.rows, q] for typ, q in zip(self.pdb.types, cfg)], axis=1
        )
        disp = np.abs(self.cube.slots[pos] - self.cube.slots[self.pieces]).sum(-1)
        corr = np.stack(
            [
                np.bincount(
                    self.cube.slot_of,
                    weights=(s == self.goal_col),
                    minlength=len(self.pieces),
                )
                for s in states
            ]
        )
        corr = np.take_along_axis(corr, pos, axis=1) / self.type
        k = np.broadcast_to(self.type, (len(states), len(self.type)))
        x = np.stack(
            [
                k / 4,
                distances / 6,
                disp / 8,
                corr,
                (distances == 0),
                (disp == 0),
                (distances == 1),
                (disp == 0) & (distances > 0),
            ],
            -1,
        ).astype(np.float32)
        index = self.reverse[pos]
        return torch.from_numpy(x), torch.from_numpy(index), cfg


class Priorities(nn.Module):
    def __init__(self, static, node_only):
        super().__init__()
        self.node_only = node_only
        self.register_buffer("adj", torch.from_numpy(static))
        self.embed = nn.Linear(8, 16)
        self.update = nn.Linear(48, 16)
        self.head = nn.Linear(16, 2)

    def forward(self, x, index):
        h = self.embed(x).tanh()
        if self.node_only:
            a, b = h, h
        else:
            a = self.adj @ h
            row = torch.arange(len(h))[:, None]
            b = (self.adj @ h[row, index.argsort(-1)])[row, index]
        pred = self.head((h + self.update(torch.cat([h, a, b], -1)).tanh()))
        return nn.functional.softplus(pred)


def dataset(geo, size, seed, seen):
    cube, pdb = geo.cube, geo.pdb
    rng = np.random.default_rng(seed)
    roots = []
    targets = []
    y = []
    while len(roots) < size:
        k = int(rng.integers(6, 13))
        hist, word = cube.walks(32, k, rng)
        for state, w in zip(hist, word):
            key = state[-1].astype(np.uint8).tobytes()
            if key in seen:
                continue
            seen.add(key)
            j = int(rng.integers(2, k + 1))
            roots.append(state[-1])
            targets.append(state[j - 1])
            y.append(cube.inv[w[j - 1]])
            if len(roots) == size:
                break
    feats = []
    pos = []
    dists = []
    for i in range(0, size, 96):
        x, loc, _ = geo.extract(np.stack(roots[i : i + 96]))
        q = pdb.encode(np.stack(targets[i : i + 96]))
        nxt = [t.transition[z] for t, z in zip(pdb.types, q)]
        d = pdb.distances(nxt)
        feats.append(x)
        pos.append(loc)
        dists.append(torch.from_numpy(np.concatenate(d, axis=1)))
    return (
        torch.cat(feats),
        torch.cat(pos),
        torch.cat(dists),
        torch.tensor(y, dtype=torch.long),
    )


def fit(features, train, validation, node, seed=409):
    torch.manual_seed(seed)
    model = Priorities(features.static, node)
    opt = torch.optim.AdamW(model.parameters(), lr=0.009)

    def loss(batch, idx):
        x, loc, d, y = [v[idx] for v in batch]
        d = d.float()
        w = model(x, loc)
        pred = -(w[:, :, 0, None] * d + w[:, :, 1, None] * (d * d / 4)).sum(1) / 4
        return nn.functional.cross_entropy(pred, y)

    best = float("inf")
    logs = []
    for epoch in range(26):
        for idx in torch.randperm(len(train[0])).split(128):
            opt.zero_grad()
            l = loss(train, idx)
            l.backward()
            opt.step()
        with torch.no_grad():
            val = np.mean(
                [
                    loss(validation, idx).item()
                    for idx in torch.arange(len(validation[0])).split(128)
                ]
            )
        logs.append(float(val))
        if val < best:
            best = val
            weights = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(weights)
    return model.eval(), logs


def cached_beam(cube, pdb, geo, net, tail, state, width, mode):
    begin = time.process_time()
    if net is not None:
        with torch.no_grad():
            x, loc, q = geo.extract(state[None])
            w = net(x, loc)[0].numpy()
        piece_groups = np.split(w, np.cumsum([len(t.slots) for t in pdb.types])[:-1])
    else:
        q = pdb.encode(state[None])
        piece_groups = [None] * len(pdb.types)
    tables = []
    for typ, g in zip(pdb.types, piece_groups):
        if mode == "sum":
            tables.append(typ.dist)
        elif mode == "square":
            tables.append(typ.dist.astype(np.uint16) ** 2)
        elif mode.startswith("classic:"):
            _, alpha, exponent, equal_types = mode.split(":")
            index = len(tables)
            initial = typ.dist[typ.rows, q[index][0]].astype(np.float32)
            weights = (1 + initial) ** int(alpha)
            if equal_types == "yes":
                weights /= len(typ.slots)
            d = typ.dist.astype(np.float32) ** int(exponent)
            tables.append(d * weights[:, None])
        else:
            d = typ.dist.astype(np.float32)
            tables.append(d * g[:, 0, None] + d * d * g[:, 1, None] / 4)
    paths = [()]
    s = state[None]
    seen = {state.tobytes()}
    count = 0
    for depth in range(13):
        for v, path in zip(s, paths):
            sf = tail.get(v.tobytes())
            if sf is not None and len(path) + len(sf) <= 12:
                return path + sf, count, time.process_time() - begin
        if depth == 12:
            break
        children = s[:, cube.gather]
        for j, group in enumerate(children):
            for a, child in enumerate(group):
                sf = tail.get(child.tobytes())
                if sf is not None and depth + 1 + len(sf) <= 12:
                    return (
                        paths[j] + (a,) + sf,
                        count + j + 1,
                        time.process_time() - begin,
                    )
        nxt = [typ.transition[c] for c, typ in zip(q, pdb.types)]
        scores = sum(
            table[typ.rows[None, :, None], sub].sum(1)
            for typ, table, sub in zip(pdb.types, tables, nxt)
        )
        ids = np.argsort(scores.ravel(), kind="stable")
        pk = []
        ak = []
        states = []
        for i in ids:
            p, a = divmod(int(i), cube.M)
            v = children[p, a]
            key = v.tobytes()
            if key in seen:
                continue
            seen.add(key)
            pk.append(p)
            ak.append(a)
            states.append(v)
            if len(states) == width:
                break
        count += len(s)
        if not pk:
            break
        paths = [paths[p] + (a,) for p, a in zip(pk, ak)]
        s = np.stack(states)
        q = [sub[pk, :, ak] for sub in nxt]
    return None, count, time.process_time() - begin


def run(root, out):
    color, encode, load, replay, sample, *_ = load_modules(root)
    cube = load(root / "cubetransfer.zip")("3333")
    torch.set_num_threads(1)
    pdb = CubieTables(cube)
    geo = RootFeatures(cube, pdb)
    tail = ball3(cube)
    seen = set()
    train = dataset(geo, 4096, 183911, seen)
    val = dataset(geo, 512, 981974, seen)
    nets = {}
    logs = {}
    for mode in ("graph", "node"):
        t = time.process_time()
        net, log = fit(geo, train, val, mode == "node")
        logs[mode] = dict(loss=log, train_seconds=time.process_time() - t)
        torch.save(net.state_dict(), out / f"cache_{mode}.pt")
        nets[mode] = net
    (out / "cache_training.json").write_text(json.dumps(logs, indent=2) + "\n")
    palette = "aAbBcCdD"
    for fn in ["paths_4d.jsonl", "validation_4d.jsonl", "strong_test.jsonl"]:
        for line in (out / fn).read_text().splitlines():
            r = json.loads(line)
            seen.add(bytes(palette.index(c) for c in r["start"]))
    with (out / "cache_test.jsonl").open("w") as f:
        for k in (6, 8, 10):
            cnt = 0
            for state, word in sample(cube, k, 100, 8773491):
                state = state.astype(np.uint8)
                key = state.tobytes()
                if key in seen:
                    continue
                seen.add(key)
                cnt += 1
                r = dict(
                    case=(k - 6) // 2 * 64 + cnt,
                    walk=k,
                    start=color(state),
                    scramble=" ".join(encode(cube.moves[a]) for a in word),
                    methods={},
                )
                for width in (4, 16, 32):
                    for mode in ("graph", "node", "sum", "square"):
                        sol, n, t = cached_beam(
                            cube, pdb, geo, nets.get(mode), tail, state, width, mode
                        )
                        if sol is not None:
                            assert np.array_equal(replay(cube, state, sol), cube.solved)
                        r["methods"][f"{mode}_w{width}"] = dict(
                            solution=None
                            if sol is None
                            else " ".join(encode(cube.moves[a]) for a in sol),
                            expanded=n,
                            cpu_seconds=t,
                        )
                f.write(json.dumps(r) + "\n")
                if cnt == 64:
                    break
            assert cnt == 64
            f.flush()
            print("finished", k, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    run(a.root.resolve(), a.out)
