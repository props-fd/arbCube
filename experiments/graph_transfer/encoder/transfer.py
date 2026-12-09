"""Probe a frozen cubie-slot encoder with condition-matched target-trained readouts."""

import argparse
import hashlib
import io
import json
import math
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
SEEDS = (281, 367)
MODES = ("source", "source_rewired", "random", "random_rewired", "raw", "geometry")


def sha(x):
    return hashlib.sha256(x).hexdigest()


def digest_state(s):
    return sha(s.astype("uint8").tobytes())


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def read_jsonl(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def prepare_imports(study):
    sys.path.insert(0, str(study / "solutions"))
    from puzzle import color_string, decode_move, encode_move, load_engine, replay

    return load_engine, color_string, decode_move, encode_move, replay


def train_data(cube, seed, excluded, encode_move):
    rng = np.random.default_rng((seed, cube.d, 781541))
    seen = set(excluded)
    states, labels, records = [], [], []
    while len(states) < 1024:
        depth = int(rng.integers(2, 9))
        obs, moves = cube.walks(1, depth, rng)
        state, ids = obs[0, -1], moves[0]
        key = digest_state(state)
        if key in seen or cube.is_solved(state):
            continue
        seen.add(key)
        states.append(state)
        labels.append(int(cube.inv[ids[-1]]))
        records.append(
            {
                "state_sha256": key,
                "scramble": " ".join(encode_move(cube.moves[k]) for k in ids),
            }
        )
    return np.stack(states), torch.tensor(labels), records


def permutation(graph, seed):
    """Geometry pilot's degree, node-type and fixedness strata."""
    groups = torch.stack(
        [graph.k, graph.static[:, 2], (graph.A_static[0] > 0).sum(1)], dim=1
    ).numpy()
    rng = np.random.default_rng(seed)
    order = np.arange(len(groups))
    for signature in np.unique(groups, axis=0):
        ids = rng.permutation(np.flatnonzero((groups == signature).all(axis=1)))
        order[ids] = np.roll(ids, 1)
    return torch.from_numpy(order)


class FeatureMap:
    def __init__(self, graph, mode, net, seed):
        self.g, self.mode, self.net = graph, mode, net
        self.adj, self.home_perm = graph.A_static, None
        if mode.endswith("_rewired"):
            perm = permutation(graph, seed)
            self.adj = self.adj[:, perm][:, :, perm]
            self.home_perm = permutation(graph, seed + 1000)
        # Every move in a face uses the same list of affected source slots.
        d, m = graph.cube.d, graph.cube.M
        ps = graph.ps.reshape(2 * d, m // (2 * d), -1)
        assert torch.equal(ps, ps[:, :1].expand_as(ps))
        self.face_nodes = ps[:, 0]
        self.n_context = {"geometry": 0, "raw": 9}.get(mode, 128)

    @torch.no_grad()
    def __call__(self, states):
        g = self.g
        x, home, delta = g.features(torch.from_numpy(states).long())
        batch = len(states)
        features = torch.cat((delta.clamp_min(0), (-delta).clamp_min(0)), dim=-1)
        faces, face_size = self.face_nodes.shape
        effects = features.reshape(batch, faces, -1, face_size, 4)
        physical = effects.mean(dim=-2).reshape(batch, g.cube.M, 4)
        if self.mode == "geometry":
            return physical
        if self.mode == "raw":
            h = x
        else:
            if self.home_perm is not None:
                home = home[:, self.home_perm]
            h = self.net.inp(x)
            for layer in self.net.layers:
                h = layer(h, self.adj, home)
        # Group a face's candidate moves, sharing the same slot embeddings.
        context = torch.einsum("bfmnc,bfnh->bfmch", effects, h[:, self.face_nodes])
        context = context.reshape(batch, g.cube.M, -1) / face_size
        return torch.cat([physical, context], dim=-1)


def fit(fmap, states, labels):
    first = fmap(states[:8])
    z = torch.empty((len(states), *first.shape[1:]))
    for offset in range(0, len(states), 8):
        z[offset : offset + 8] = (
            first if offset == 0 else fmap(states[offset : offset + 8])
        )
    z -= z.mean(1, keepdim=True)
    # RMS in blocks avoids a second full-size workspace for the 5D features.
    rms = (
        sum(t.square().sum((0, 1)) for t in z.split(16))
        .div(len(states) * z.shape[1])
        .sqrt()
        .clamp_min(1e-5)
    )
    scale = rms.reciprocal()
    if fmap.n_context:
        scale[4:] /= math.sqrt(fmap.n_context)
    z *= scale
    w = torch.zeros(z.shape[-1], requires_grad=True)
    opt = torch.optim.LBFGS(
        [w],
        lr=1.0,
        max_iter=40,
        tolerance_grad=1e-6,
        tolerance_change=1e-8,
        line_search_fn="strong_wolfe",
    )

    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(z @ w, labels) + 0.0025 * w.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return w.detach() * scale, float(F.cross_entropy(z @ w, labels))


class Policy:
    def __init__(self, fmap, w):
        self.fmap, self.w = fmap, w

    @torch.no_grad()
    def logits(self, states):
        return self.fmap(states) @ self.w


def search(cube, policy, states, width=4, cap=8):
    """Batch independent beams, with stable tie breaks and full path backtracking."""
    allpaths = []
    for start in range(0, len(states), 4):
        cases = states[start : start + 4]
        batch = len(cases)
        s = cases[:, None].astype("uint8")
        last = np.full((batch, 1), cube.M)
        scores = np.zeros((batch, 1))
        trajectories = np.zeros((batch, 1, 0), dtype=int)
        paths = [None] * batch
        for depth in range(cap + 1):
            goals = (s == cube.solved).all(-1)
            for i in range(batch):
                if paths[i] is None and goals[i].any():
                    paths[i] = trajectories[i, np.flatnonzero(goals[i])[0]].tolist()
            if depth == cap or all(p is not None for p in paths):
                break
            prev = s.shape[1]
            logits = policy.logits(s.reshape(batch * prev, -1)).reshape(
                batch, prev, cube.M
            )
            score = logits.log_softmax(-1).numpy() + scores[:, :, None]
            score[~cube.allowed[last]] = -np.inf
            score = score.reshape(batch, -1)
            idx = np.argsort(-score, axis=1, kind="stable")[:, :width]
            parent, last = np.divmod(idx, cube.M)
            rows = np.arange(batch)[:, None]
            s = np.take_along_axis(s[rows, parent], cube.gather[last], axis=2)
            trajectories = np.concatenate(
                (trajectories[rows, parent], last[:, :, None]), axis=2
            )
            scores = score[rows, idx]
        allpaths.extend(paths)
    return allpaths


def run(args):
    load_engine, color_string, decode_move, encode_move, replay = prepare_imports(
        args.study
    )
    Cube = load_engine(args.archive)
    from gnn import GNN, Graph

    torch.set_num_threads(1)
    with zipfile.ZipFile(args.archive) as f:
        weights = f.read("cubetransfer/out_slot/gnn_333.pt")
    source = GNN().eval()
    source.add_puzzle("333")
    source.load_state_dict(
        torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)
    )
    args.out.mkdir(exist_ok=True, parents=True)
    tests = read_jsonl(args.cases)
    for d in args.dimensions:
        cube = Cube("3" * d)
        graph = Graph(cube, "cpu")
        rows = [r for r in tests if r["dimension"] == d]
        assert len(rows) == 128 and all(r["walk_length"] == 6 for r in rows)
        states = []
        for r in rows:
            ids = [decode_move(t, cube) for t in r["scramble"].split()]
            state = replay(cube, cube.solved, ids)
            assert color_string(state) == r["start"]
            states.append(state)
        states = np.stack(states)
        excluded = {digest_state(s) for s in states}
        assert len(excluded) == len(rows)
        all_weights = {}
        for seed in SEEDS:
            torch.manual_seed(seed)
            random = GNN().eval()
            training, labels, train_records = train_data(
                cube, seed, excluded, encode_move
            )
            name = f"{d}d_seed{seed}"
            with (args.out / f"train_{name}.jsonl").open("w") as f:
                for r in train_records:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")
            with (args.out / f"paths_{name}.jsonl").open("w") as f:
                for mode in MODES:
                    t0 = time.perf_counter()
                    net = random if mode.startswith("random") else source
                    fmap = FeatureMap(graph, mode, net, seed + 21001)
                    w, loss = fit(fmap, training, labels)
                    all_weights[f"{seed}_{mode}"] = w.numpy()
                    paths = search(cube, Policy(fmap, w), states)
                    for r, s, path in zip(rows, states, paths):
                        if path is not None and (
                            len(path) > 8 or not cube.is_solved(replay(cube, s, path))
                        ):
                            raise ValueError(
                                "failed independent forward-permutation replay"
                            )
                        result = {
                            "dimension": d,
                            "seed": seed,
                            "mode": mode,
                            "case": r["case"],
                            "start": r["start"],
                            "scramble": r["scramble"],
                            "solution": None
                            if path is None
                            else " ".join(encode_move(cube.moves[k]) for k in path),
                        }
                        f.write(json.dumps(result, separators=(",", ":")) + "\n")
                    f.flush()
                    print(
                        d,
                        seed,
                        mode,
                        sum(p is not None for p in paths),
                        round(loss, 3),
                        round(time.perf_counter() - t0, 2),
                        flush=True,
                    )
            np.savez_compressed(args.out / f"readouts_{d}d.npz", **all_weights)
        write_json(
            args.out / f"metadata_{d}d.json",
            {
                "dimension": d,
                "seeds": list(SEEDS),
                "modes": list(MODES),
                "cases_sha256": sha(args.cases.read_bytes()),
                "archive_sha256": sha(args.archive.read_bytes()),
                "source_sha256": sha(weights),
                "torch": str(torch.__version__),
                "numpy": str(np.__version__),
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--study",
        type=Path,
        required=True,
        help="existing experiments/dimension_transfer directory",
    )
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--cases", type=Path, default=HERE.parent / "cases.jsonl")
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--dimensions", type=int, nargs="+", choices=(4, 5), default=[4, 5])
    run(p.parse_args())
