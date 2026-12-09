"""Train on 3D nine-cubie move patches; lift the same move scorer to 4D and 5D."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "solutions"))
from puzzle import DEFAULT_ARCHIVE, load_engine, sample, color_string, encode_move
from search import beam, perimeter, pack


class MovePatches:
    """Split each turned layer into 3×3 patches indexed by its spectator coordinates.

    The color set of an entire piece identifies its home in a side-three puzzle.
    For each patch node, measure sticker correctness and positional error before
    and after the candidate turn. In local mode only three axes enter these
    statistics; full mode includes all axes. Both definitions coincide in 3D.
    """

    def __init__(self, cube):
        self.cube = cube
        d = cube.d
        # Sentinel at the end of each input for coordinates without a sticker.
        lookup = np.full((len(cube.slots), d), len(cube.solved), dtype=int)
        lookup[cube.slot_of, cube.axis] = np.arange(len(cube.pos))
        self.lookup = lookup
        self.solved = np.append(cube.solved, 2 * d)
        self.coords = cube.slots // 2
        axes = []
        ids = []
        for m in cube.moves:
            a = m["axis"]
            i, j, _ = m["plane"]
            axes.append([k in (a, i, j) for k in range(d)])
            rest = [k for k in range(d) if k not in (a, i, j)]
            slots = np.flatnonzero(cube.slots[:, a] == m["layer"])
            order = sorted(slots, key=lambda u: tuple(cube.slots[u, rest + [i, j]]))
            ids.append(np.array(order).reshape(-1, 9))
        self.ids = np.array(ids)
        self.axes = np.array(axes)[:, None, None, :]
        after_id = cube.slot_perm[np.arange(cube.M)[:, None, None], self.ids]
        self.start_coord = self.coords[self.ids]
        self.next_coord = self.coords[after_id]
        self.faces = lookup[self.ids]
        safe_perm = np.concatenate((cube.perm, np.full((cube.M, 1), len(cube.solved))), axis=1)
        self.after_color = self.solved[
            safe_perm[np.arange(cube.M)[:, None, None, None], self.faces]
        ]
        self.start_color = self.solved[self.faces]
        self.present = self.faces != len(cube.solved)

    def describe(self, states, local):
        d = self.cube.d
        padded = np.pad(states, ((0, 0), (0, 1)), constant_values=2 * d)
        colors = padded[:, self.lookup]
        # A piece's home coordinate along an axis is +1 or -1 if it has the
        # corresponding color, and zero otherwise (one interior slice).
        home = np.stack(
            [
                (colors == 2 * k + 1).any(-1).astype("int8")
                - (colors == 2 * k).any(-1).astype("int8")
                for k in range(d)
            ],
            axis=-1,
        )[:, self.ids]
        colors = padded[:, self.faces]
        axes = self.axes if local else np.ones_like(self.axes)
        mask = self.present & axes
        k = mask.sum(-1)
        nd = 3 if local else d
        correct = (colors == self.start_color) & mask
        after = (colors == self.after_color) & mask
        dist1 = (np.abs(home - self.start_coord) * axes).sum(-1)
        dist2 = (np.abs(home - self.next_coord) * axes).sum(-1)
        arity = np.broadcast_to(k / nd, dist1.shape)
        features = np.stack(
            (
                arity,
                correct.sum(-1) / k,
                after.sum(-1) / k,
                ((~correct) & after & mask).sum(-1) / k,
                (correct & (~after)).sum(-1) / k,
                dist1 / (2 * nd),
                dist2 / (2 * nd),
                dist1 == 0,
                dist2 == 0,
            ),
            axis=-1,
        )
        return torch.from_numpy(features.astype("float32"))


class PatchNet(nn.Module):
    """Shared grid convolution then mean over nine cubies and over parallel patches."""

    def __init__(self):
        super().__init__()
        pt = np.array([(i, j) for i in range(3) for j in range(3)])
        adj = (np.abs(pt[:, None, :] - pt[None, :, :]).sum(-1) == 1).astype("float32")
        self.register_buffer("adj", torch.from_numpy(adj / adj.sum(-1, keepdims=True)))
        self.embed = nn.Linear(9, 24)
        self.layer = nn.Linear(48, 24)
        self.head = nn.Sequential(nn.Linear(24, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x):
        h = self.embed(x).relu()
        h = h + self.layer(torch.cat((h, self.adj @ h), -1)).relu()
        return self.head(h.mean((-3, -2))).squeeze(-1)


class PatchPolicy:
    def __init__(self, net, geometry, local):
        self.net, self.geometry, self.local = net, geometry, local

    @torch.inference_mode()
    def logits(self, states, _):
        return self.net(self.geometry.describe(states, self.local))


def source_data(cube, count, seed, exclude):
    rng = np.random.default_rng(seed)
    states, targets = [], []
    while len(states) < count:
        paths, moves = cube.walks(256, 14, rng)
        steps = rng.integers(1, 14, len(paths))
        for i, t in enumerate(steps):
            s = paths[i, t]
            key = s.astype("uint8").tobytes()
            if key in exclude or cube.is_solved(s):
                continue
            exclude.add(key)
            states.append(s)
            targets.append(cube.inv[moves[i, t]])
            if len(states) == count:
                break
    return np.stack(states), torch.tensor(targets, dtype=torch.long)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    args = ap.parse_args()
    Cube = load_engine(args.archive)
    torch.set_num_threads(1)
    path = HERE / "results"
    path.mkdir(exist_ok=True)
    source = Cube("333")
    geom = MovePatches(source)
    # Use the search study's exact same endpoints within each depth for paired comparisons.
    suites = {
        (d, k): list(sample(Cube("3" * d), k, 48, 513280)) for d in (3, 4, 5) for k in (4, 6, 8)
    }
    excluded = {
        s.astype("uint8").tobytes() for (d, _), cases in suites.items() if d == 3 for s, _ in cases
    }
    train, y = source_data(source, 16384, 1865, excluded)
    val, vy = source_data(source, 2048, 4241, excluded)
    if not torch.equal(geom.describe(train[:12], True), geom.describe(train[:12], False)):
        raise AssertionError("source feature definitions must coincide")
    x = torch.cat([geom.describe(a, True) for a in np.array_split(train, 64)])
    vx = torch.cat([geom.describe(a, True) for a in np.array_split(val, 8)])
    models, training = [], []
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        net = PatchNet()
        opt = torch.optim.AdamW(net.parameters(), lr=0.003)
        best = float("inf")
        history = []
        for epoch in range(16):
            for batch in torch.randperm(len(x)).split(256):
                loss = nn.functional.cross_entropy(net(x[batch]), y[batch])
                opt.zero_grad()
                loss.backward()
                opt.step()
            with torch.no_grad():
                v = nn.functional.cross_entropy(net(vx), vy).item()
            history.append(v)
            if v < best:
                best = v
                weights = {k: w.detach().clone() for k, w in net.state_dict().items()}
        net.load_state_dict(weights)
        net.eval()
        torch.save(weights, path / f"source_{seed}.pt")
        models.append(net)
        training.append(dict(seed=seed, val_losses=history, epoch=int(np.argmin(history)) + 1))
    (path / "training.json").write_text(
        json.dumps(
            dict(
                train=len(train),
                val=len(val),
                depths="2..14",
                epochs=16,
                selection="source validation cross-entropy",
                runs=training,
            ),
            indent=2,
        )
        + "\n"
    )
    with (path / "patch_paths.jsonl").open("w") as f:
        for d in (3, 4, 5):
            cube = Cube("3" * d)
            geometry = MovePatches(cube)
            tails = perimeter(cube)
            for k in (4, 6, 8):
                for state, word in suites[d, k]:
                    row = dict(
                        dimension=d,
                        walk_length=k,
                        start=color_string(state),
                        scramble=" ".join(encode_move(cube.moves[a]) for a in word),
                        methods={},
                    )
                    for seed, net in enumerate(models):
                        for variant, local in [("axes", True), ("all", False)]:
                            if d == 3 and not local:
                                row["methods"][f"all_{seed}"] = row["methods"][f"axes_{seed}"]
                                continue
                            policy = PatchPolicy(net, geometry, local)
                            logits = policy.logits(state[None], None)[0].numpy()
                            truth = int(cube.inv[word[-1]])
                            plain, _, n = beam(cube, state, policy, "patch", tails, k + 2, width=4)
                            r = pack(cube, state, plain, n)
                            r["inverse_rank"] = float(
                                1
                                + (logits > logits[truth]).sum()
                                + 0.5 * ((logits == logits[truth]).sum() - 1)
                            )
                            row["methods"][f"{variant}_{seed}"] = r
                    f.write(json.dumps(row) + "\n")
                f.flush()
                print(d, k, flush=True)


if __name__ == "__main__":
    main()
