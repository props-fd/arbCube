"""Matched capacity beam search with target pattern databases, learned and hybrid rankings."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import torch

from cubie_table import CubieTables


HERE = Path(__file__).resolve().parent
CLASSICAL = ("sum", "square", "max", "stickers", "soft")
MIXES = (0.10, 0.25, 0.50, 0.75)
WIDTH = 4
LIMIT = 12


def load_modules(root):
    sys.path.insert(0, str(root / "experiments/dimension_transfer/solutions"))
    sys.path.insert(0, str(root / "experiments/graph_transfer/encoder"))
    from puzzle import color_string, encode_move, load_engine, replay, sample
    from search import perimeter
    from transfer import FeatureMap, Policy

    return (
        color_string,
        encode_move,
        load_engine,
        replay,
        sample,
        perimeter,
        FeatureMap,
        Policy,
    )


def neural(cube, root, FeatureMap, Policy):
    from gnn import GNN, Graph

    model = GNN().eval()
    model.add_puzzle("333")
    with zipfile.ZipFile(root / "cubetransfer.zip") as f:
        ckpt = f.read("cubetransfer/out_slot/gnn_333.pt")
    model.load_state_dict(
        torch.load(io.BytesIO(ckpt), map_location="cpu", weights_only=True)
    )
    headfile = (
        root / "experiments/graph_transfer/encoder/results" / f"readouts_{cube.d}d.npz"
    )
    with np.load(headfile) as data:
        weights = torch.from_numpy(data["281_source"])
    return Policy(FeatureMap(Graph(cube, "cpu"), "source", model, 21282), weights)


def exclude(root, dim):
    old = set()
    graph = root / "experiments/graph_transfer"
    for file in (graph / "encoder/results").glob(f"train_{dim}d_seed*.jsonl"):
        old.update(json.loads(s)["state_sha256"] for s in file.read_text().splitlines())
    files = [graph / "cases.jsonl", graph / "encoder/results/replication_cases.jsonl"]
    dt = root / "experiments/dimension_transfer"
    files.extend(
        [
            dt / "patches/results/patch_paths.jsonl",
            dt / "patches/results/confirmation_paths.jsonl",
        ]
    )
    palette = "aAbBcCdDeE"
    for f in files:
        for line in f.read_text().splitlines():
            row = json.loads(line)
            if row.get("dimension") == dim:
                old.add(
                    hashlib.sha256(
                        bytes(palette.index(c) for c in row["start"])
                    ).hexdigest()
                )
    return old


def starts(cube, root, sample):
    used = exclude(root, cube.d)
    groups = {}
    for part, n, seed in [("validation", 24, 6103712), ("test", 64, 8319052)]:
        cases = []
        for k in (6, 8, 10):
            got = 0
            for state, word in sample(cube, k, n + 64, seed):
                sig = hashlib.sha256(state.astype(np.uint8).tobytes()).hexdigest()
                if sig in used:
                    continue
                used.add(sig)
                cases.append((state.astype(np.uint8), word, k))
                got += 1
                if got == n:
                    break
            assert got == n
        groups[part] = cases
    return groups


def scale(x):
    return (x - x.mean()) / max(float(x.std()), 1.0e-8)


def logsoft(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def search(
    cube, pdb, neural, tail, start, baseline, weight, width=WIDTH, check_children=False
):
    begin = time.process_time()
    states = start[None]
    paths = [()]
    visited = {start.tobytes()}
    needs_pdb = weight < 1 and baseline != "stickers"
    cfg = pdb.encode(states) if needs_pdb else []
    prior_classic = prior_learned = np.zeros(1)
    last = np.full(1, cube.M)
    count = 0
    for depth in range(LIMIT + 1):
        for state, word in zip(states, paths):
            finish = tail.get(state.tobytes())
            if finish is not None and depth + len(finish) <= LIMIT:
                return word + finish, count, time.process_time() - begin
        if depth == LIMIT:
            break
        if check_children:
            children = states[:, cube.gather]
            for parent, group in enumerate(children):
                for action, child in enumerate(group):
                    suffix = tail.get(child.tobytes())
                    if suffix is not None and depth + 1 + len(suffix) <= LIMIT:
                        return (
                            paths[parent] + (action,) + suffix,
                            count + parent + 1,
                            time.process_time() - begin,
                        )
        symbolic = None
        if weight < 1:
            if needs_pdb:
                next_cfg, agg = pdb.successors(cfg)
            if baseline in ("sum", "square"):
                symbolic = -agg[baseline]
            elif baseline == "max":
                symbolic = -agg["max"] - agg["sum"] / (pdb.n_pieces * 100)
            elif baseline == "stickers":
                symbolic = -(states[:, cube.gather] != cube.solved).sum(-1)
            elif baseline == "soft":
                each = -agg["sum"] / agg["sum"].std(-1, keepdims=True).clip(1)
                symbolic = prior_classic[:, None] + logsoft(each)
            else:
                raise ValueError(baseline)
        learned = None
        if weight > 0:
            step = neural.logits(states).log_softmax(-1).numpy()
            learned = prior_learned[:, None] + step
        if weight == 0:
            scores = symbolic
        elif weight == 1:
            scores = learned
        else:
            scores = (1 - weight) * scale(symbolic) + weight * scale(learned)
        # Immediate inverses are pruned. All methods use the same deterministic ordering.
        if depth:
            scores = scores.astype(float, copy=True)
            scores[np.arange(len(last)), cube.inv[last]] = -np.inf
        ordered = np.argsort(-scores.ravel(), kind="stable")
        newstates = []
        parents = []
        moves = []
        for index in ordered:
            parent, m = divmod(int(index), cube.M)
            if not np.isfinite(scores[parent, m]):
                break
            state = states[parent, cube.gather[m]]
            key = state.tobytes()
            if key in visited:
                continue
            visited.add(key)
            newstates.append(state)
            parents.append(parent)
            moves.append(m)
            if len(newstates) == width:
                break
        count += len(states)
        if not newstates:
            break
        parents = np.array(parents)
        moves = np.array(moves)
        if needs_pdb:
            cfg = [x[parents, :, moves] for x in next_cfg]
        if weight < 1:
            prior_classic = symbolic[parents, moves]
        if weight > 0:
            prior_learned = learned[parents, moves]
        states = np.stack(newstates)
        last = moves
        paths = [paths[p] + (int(m),) for p, m in zip(parents, moves)]
    return None, count, time.process_time() - begin


def execute(root, out, dim):
    color, encode, load, replay, sample, perimeter, FeatureMap, Policy = load_modules(
        root
    )
    Cube = load(root / "cubetransfer.zip")
    cube = Cube("3" * dim)
    torch.set_num_threads(1)
    prob = neural(cube, root, FeatureMap, Policy)
    t = time.perf_counter()
    pdb = CubieTables(cube)
    pt = time.perf_counter() - t
    t = time.perf_counter()
    tail = perimeter(cube)
    tt = time.perf_counter() - t
    cases = starts(cube, root, sample)
    windows = {
        part: [
            dict(
                case=i + 1,
                walk=k,
                dimension=dim,
                start=color(state),
                scramble=" ".join(encode(cube.moves[a]) for a in word),
                methods={},
            )
            for i, (state, word, k) in enumerate(rows)
        ]
        for part, rows in cases.items()
    }

    def test(part, name, base, weight):
        wins = expanded = 0
        for record, (start, word, _) in zip(windows[part], cases[part]):
            assert np.array_equal(replay(cube, cube.solved, word), start)
            sol, n, seconds = search(cube, pdb, prob, tail, start, base, weight)
            if sol is not None:
                assert np.array_equal(replay(cube, start, sol), cube.solved)
            record["methods"][name] = dict(
                solution=None
                if sol is None
                else " ".join(encode(cube.moves[a]) for a in sol),
                expanded=n,
                seconds=seconds,
            )
            wins += int(sol is not None)
            expanded += n
        print(part, dim, name, wins, expanded, flush=True)
        return wins, -expanded

    candidates = {k: test("validation", k, k, 0) for k in CLASSICAL}
    best = max(candidates, key=candidates.get)
    # Complete validation before reading any held-out outcomes.
    mixed = {k: test("validation", f"hybrid{k}", best, k) for k in MIXES}
    w = max(mixed, key=mixed.get)
    selection = dict(
        dimension=dim,
        classical=best,
        weight=w,
        table_seconds=pt,
        perimeter_seconds=tt,
        perimeter_size=len(tail),
        reachable_pattern_entries=sum(int((typ.dist < 255).sum()) for typ in pdb.types),
    )
    (out / f"selection_{dim}d.json").write_text(json.dumps(selection, indent=2) + "\n")
    (out / f"validation_{dim}d.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in windows["validation"])
    )
    # Interleave cases and methods in future timing work; here times are descriptive.
    for b in CLASSICAL:
        test("test", b, b, 0)
    test("test", "gnn", best, 1)
    test("test", "hybrid", best, w)
    (out / f"paths_{dim}d.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in windows["test"])
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--dimension", type=int, default=4, choices=(4, 5))
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    execute(a.root.resolve(), a.out, a.dimension)
