"""Freeze validation choices, evaluate the sealed board split, and replay bounded beam solves."""

import argparse
import ctypes as C
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
import torch
from train import HERE, GRID, Rank, geometry, unpack
from prepare import KEY, UINT, lib
from boost import score as boost_score
from threadpoolctl import threadpool_limits


def freeze(out):
    frozen = {}
    for kind, configs in GRID.items():
        paths = list(out.glob(f"{kind}_*_931.json"))
        if len(paths) != len(configs):
            raise RuntimeError(f"Incomplete {kind} grid")
        records = [(json.loads(p.read_text())["selection_loss"], p.stem) for p in paths]
        frozen[kind] = min(records)[1]
    for name in ("classical", "boost"):
        if not (out / f"{name}.json").exists():
            raise RuntimeError(f"Missing {name} validation")
    dest = out / "frozen.json"
    if dest.exists():
        assert json.loads(dest.read_text()) == frozen
    else:
        dest.write_text(json.dumps(frozen, indent=2) + "\n")
    return frozen


def load_models(out, frozen):
    methods = {}
    c = json.loads((out / "classical.json").read_text())["chosen_grid"]["params"]
    w, b, t = c

    def heuristic(x):
        root = x[:, :, 0].astype("f4")
        leaf = x[:, :, 1:].astype("f4")
        r = root.max(-1) + w * root.mean(-1)
        u = 1 + (leaf.max(-1) + w * leaf.mean(-1)).min(-1)
        return np.where(root[..., 0] < 255, -(np.maximum(r, u) + b * r) * t, -1e4)

    methods["classical"] = heuristic
    ck = dict(np.load(out / "linear.npz"))

    def linear(x):
        f, m = geometry(x)
        return np.where(m, (f - ck["mean"]) / ck["std"] @ ck["w"], -1e4)

    methods["linear"] = linear
    tree, temp = joblib.load(out / "boost.joblib")
    methods["boost"] = lambda x: boost_score(tree, x) * temp
    for name, tag in frozen.items():
        z = torch.load(out / f"{tag}.pt", weights_only=True, map_location="cpu")
        model = Rank(z["kind"], z["width"], z["layers"])
        model.load_state_dict(z["params"])
        model.eval()

        def make(net):
            @torch.inference_mode()
            def scores(x):
                return torch.cat(
                    [net(s) for s in torch.as_tensor(x).split(512)]
                ).numpy()

            return scores

        methods[name] = make(model)
    return methods


def interval(a):
    values = a.reshape(len(a), -1).mean(1)
    rng = np.random.default_rng(871)
    trials = np.concatenate(
        [values[rng.integers(len(a), size=(100, len(a)))].mean(1) for _ in range(50)]
    )
    return [float(values.mean()), *np.quantile(trials, [0.025, 0.975]).tolist()]


def solve_beam(bank, score, start, groups, goal, cap=24, width=8):
    # Every frontier member contains (state, route, cumulative cost); duplicate states
    # merge within a search and per-start transposition tables skip prior expansions.
    n = len(start)
    frontier = [[(int(s), (), 0.0)] for s in start]
    visited = [{int(s)} for s in start]
    outcome = [None for _ in range(n)]
    expansions = np.zeros(n, int)
    permutation = np.arange(6)
    for depth in range(cap):
        flat = [(i, *item) for i, ff in enumerate(frontier) for item in ff]
        if not flat:
            break
        ids = np.array([a[0] for a in flat], int)
        b = np.array([a[1] for a in flat], np.uint64)
        g = groups[ids].astype(np.uint8)
        x = np.empty((len(b), 6, 7, 2), np.uint8)
        bank.visited_observations(b, g, len(b), x)
        z = score(x)
        z = z - z.max(1, keepdims=True)
        neglog = np.log(np.exp(z).sum(1, keepdims=True)) - z
        nxt = np.empty((len(b), 6), np.uint64)
        bank.successors(b, len(b), nxt)
        next_lists = [{} for _ in range(n)]
        for k, (i, board, path, value) in enumerate(flat):
            if outcome[i] is not None:
                continue
            expansions[i] += 1
            for m in permutation[x[k, :, 0, 0] < 255]:
                state = int(nxt[k, m])
                if state in visited[i]:
                    continue
                seq = (*path, int(m))
                if state == goal:
                    outcome[i] = seq
                    break
                v = value + float(neglog[k, m])
                entry = next_lists[i].get(state)
                if not entry or v < entry[0]:
                    next_lists[i][state] = (v, seq)
        frontier = []
        for i, candidates in enumerate(next_lists):
            if outcome[i] is not None:
                frontier.append([])
                continue
            accepted = sorted(candidates.items(), key=lambda v: (v[1][0], v[0]))[:width]
            frontier.append([(s, seq, c) for s, (c, seq) in accepted])
            visited[i].update(s for s, _ in accepted)
    return outcome, expansions


def main(a):
    torch.set_num_threads(2)
    frozen = freeze(a.out)
    methods = load_models(a.out, frozen)
    data = dict(np.load(a.cache / "test.npz"))
    # Sealed test opens here, after the grid and selections have been written.
    tr, va = [np.load(a.cache / f"{s}.npz")["board"] for s in ("train", "validation")]
    assert not set(tr) & set(va) and not set(data["board"]) & (set(tr) | set(va))
    x, y = unpack(data)
    ids = np.arange(len(y))
    n = len(data["board"])
    distance = data["d"]
    pred = {k: method(x).argmax(1) for k, method in methods.items()}
    hits = {k: y[ids, m].reshape(n, 4).astype(int) for k, m in pred.items()}
    assert all(np.all(x[ids, m, 0, 0] < 255) for m in pred.values())
    stats = {}
    for label, subset in [
        ("all", np.ones_like(distance, bool)),
        ("grammar0", np.broadcast_to(np.arange(4) == 0, distance.shape)),
        ("grammar1", np.broadcast_to(np.arange(4) == 1, distance.shape)),
        ("grammar2", np.broadcast_to(np.arange(4) == 2, distance.shape)),
        ("grammar3", np.broadcast_to(np.arange(4) == 3, distance.shape)),
    ]:
        use = np.flatnonzero(subset[0])
        stats[label] = dict(
            n=int(subset.sum()),
            correct={k: int(v[:, use].sum()) for k, v in hits.items()},
            graph_minus={
                k: interval((hits["graph"] - v)[:, use])
                for k, v in hits.items()
                if k != "graph"
            },
        )
    report = dict(
        n_boards=n,
        grammar_rows=len(y),
        train_boards=len(tr),
        validation_boards=len(va),
        test_sha256=hashlib.sha256((a.cache / "test.npz").read_bytes()).hexdigest(),
        min_depth=int(distance.min()),
        max_depth=int(distance.max()),
        mean_depth=distance.mean(0).tolist(),
        changed_distances_vs_unrestricted=(distance != distance[:, 3:]).sum(0).tolist(),
        optimal_moves_per_state=(y.sum(1).reshape(n, 4).mean(0)).tolist(),
        accuracy=stats,
    )
    np.savez_compressed(
        a.out / "test_predictions.npz",
        board=data["board"],
        optimal=y.reshape(n, 4, 6),
        distance=distance,
        **{k: m.reshape(n, 4) for k, m in pred.items()},
    )
    (a.out / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print("sealed results", stats["all"], flush=True)
    bank = lib(a.root)
    bank.visited_observations.argtypes = [KEY, UINT, C.c_int, UINT]
    bank.successors.argtypes = [KEY, C.c_int, KEY]
    from prepare import transitions
    from cube import GOAL, apply

    _, piece = transitions(a.root)
    goal = sum(int(p) << (5 * i) for i, p in enumerate(piece))
    # Predetermined first 64 boards from the shuffled sealed split, all four grammars.
    take = min(64, n)
    boards = np.repeat(data["board"][:take], 4)
    gs = np.tile(np.arange(4), take)
    names = ["U", "U2", "U'", "R", "R2", "R'"]
    results = {}
    solves = {}
    for method in ["classical", "linear", "shared", "graph"]:
        paths, expanded = solve_beam(bank, methods[method], boards, gs, goal)
        vals = np.array([len(p) if p is not None else -1 for p in paths])
        exact = distance[:take].ravel()
        results[method] = dict(
            n=len(paths),
            solved=int((vals >= 0).sum()),
            shortest=int((vals == exact).sum()),
            mean_solved_commands=float(vals[vals >= 0].mean())
            if (vals >= 0).any()
            else None,
            mean_expanded=float(expanded.mean()),
        )
        solves[method] = paths
    inverse = [2, 1, 0, 5, 4, 3]
    with (a.out / "full_routes.jsonl").open("w") as f:
        for i, board in enumerate(boards):
            j, g = divmod(i, 4)
            raw = data["routes"][j, 3, : distance[j, 3]]
            scramble = [inverse[k] for k in raw[::-1]]
            reference = data["routes"][j, g, : distance[j, g]].astype(int).tolist()

            def text(seq):
                return " ".join(names[m] for m in seq)

            solutions = {}
            for k, paths in solves.items():
                path = paths[i]
                if path is not None:
                    assert np.array_equal(apply(GOAL, scramble + list(path)), GOAL)
                    assert all(m % 3 != 1 or (g & (1 << (m // 3))) for m in path)
                solutions[k] = None if path is None else text(path)
            f.write(
                json.dumps(
                    dict(
                        board=str(board),
                        grammar=g,
                        scramble=text(scramble),
                        shortest_full_solution=text(reference),
                        beam_solutions=solutions,
                    )
                )
                + "\n"
            )
    (a.out / "beam.json").write_text(json.dumps(results, indent=2) + "\n")
    print("beam", results, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", default=HERE / "results", type=Path)
    p.add_argument("--root", type=Path, default=HERE.parent)
    with threadpool_limits(limits=2):
        main(p.parse_args())
