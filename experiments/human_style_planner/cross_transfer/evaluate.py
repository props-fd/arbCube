"""Evaluate shortest-move agreement and fixed-expansion-budget search on competition scrambles."""

import argparse
from time import perf_counter
import json
from pathlib import Path
import numpy as np
import torch
from engine import HERE, GOAL_S, TRANS, build, features, from_moves, replay_stickers
from train import Model, scores
from cube import GOAL, apply, display, parse
from planner import Oracle, PolicyScore, search


def table_score(x, weight):
    moves = x[:, :18]
    return -moves.max(-1).astype(float) - weight * moves.mean(-1)


def success(logits, y):
    return y[np.arange(len(y)), np.argmax(logits, 1)].astype(bool)


def lookup(net_result):
    if isinstance(net_result, dict):
        model = Model(net_result["kind"])
        model.load_state_dict(net_result["state"])
        model.eval()

        def score(x):
            return scores(model, torch.tensor(x, dtype=torch.float32)).numpy()

        return score
    return lambda x: table_score(x, net_result)


def traverse(lib, start, depth, limit, rank, cache, order_children=True):
    visited = 0

    def dfs(state, remaining, last):
        nonlocal visited
        if np.array_equal(state, GOAL_S):
            return ()
        if not remaining or visited >= limit:
            return None
        if not order_children:
            visited += 1
            x = features(lib, [state])
            hs = x[0, :18].max(-1)
            order = np.arange(18)
        else:
            hs, order = ranked(state)
            visited += 1
        for move in order:
            m = int(move)
            face = m // 3
            if face == last or (last >= 3 and face == last - 3) or hs[m] >= remaining:
                continue
            new = TRANS[np.arange(6), m, state]
            suffix = dfs(new, remaining - 1, face)
            if suffix is not None:
                return (m,) + suffix
        return None

    def ranked(state):
        key = state.tobytes()
        if key not in cache:
            x = features(lib, [state])
            h = x[0, :18].max(-1)
            cache[key] = (h, np.argsort(-rank(x)[0], kind="stable"))
        return cache[key]

    for remaining in range(depth, 17):
        seq = dfs(start, remaining, -1)
        if seq is not None:
            return seq, visited
        if visited >= limit:
            break
    return None, visited


def bound_interval(diff):
    rng = np.random.default_rng(902)
    diff = np.asarray(diff, dtype=float)
    boot = np.mean(diff[rng.integers(len(diff), size=(10000, len(diff)))], axis=1)
    return [float(x) for x in np.quantile(boot, [0.025, 0.975])]


def live():
    p = argparse.ArgumentParser(
        description="Find a shortest D/FR extended cross and return a full, replay-verified solve."
    )
    p.add_argument("--solve", required=True)
    p.add_argument("--limit", type=int, default=100000)
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    torch.set_num_threads(1)
    start = parse(a.solve)
    lib = build()
    state = from_moves(start)
    lower = int(features(lib, [state])[0, 18].max())
    model = lookup(
        torch.load(a.out / "graph.pt", map_location="cpu", weights_only=True)
    )
    prefix, exp = traverse(lib, state, lower, a.limit, model, {})
    if prefix is None:
        raise SystemExit(
            f"Extended cross was still unresolved after {exp} expanded nodes."
        )
    assert replay_stickers(list(start) + list(prefix))
    oracle = Oracle()
    try:
        r = search(
            tuple(start) + prefix,
            oracle,
            PolicyScore(),
            rule=True,
            beam=1,
            variants=1,
            fixed_cross="D",
        )
    finally:
        oracle.close()
    turns = list(prefix) + r["moves"]
    assert np.array_equal(apply(GOAL, list(start) + turns), GOAL)
    print(
        json.dumps(
            {
                "scramble": a.solve,
                "xcross": display(prefix),
                "expanded": exp,
                "remaining_instructions": r["instructions"],
                "full_solution": display(turns),
                "verified": True,
            },
            indent=2,
        )
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--full", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    lib = build()
    val = np.load(a.cache / "validation.npz")
    test = np.load(a.cache / "official.npz")
    x, y, states, dist = (test[k] for k in ["x", "y", "s", "d"])
    starts = [
        json.loads(line)
        for line in (HERE.parent / "data/wca_benchmark.jsonl").read_text().splitlines()
    ]
    assert len(starts) == len(y)
    methods = {"fixed_ida": 0.0, "max_pdb": 0.0}
    grid = [0.0, 0.03, 0.1, 0.3, 0.6, 1.0, 2.0, 5.0, 20.0]
    vals = [success(table_score(val["x"], w), val["y"]).mean() for w in grid]
    methods["tuned_pdb"] = grid[np.argmax(vals)]
    for n in ["flat_mlp", "shared_mlp", "graph", "rewired"]:
        methods[n] = a.out / f"{n}.pt"
    by_method = {}
    metrics = {}
    full = []
    oracle = Oracle() if a.full else None
    for name in ["typed_graph", "typed_rewired"]:
        if (a.out / f"{name}.pt").exists():
            methods[name] = a.out / f"{name}.pt"
    for name, method in methods.items():
        if isinstance(method, Path):
            method = torch.load(method, map_location="cpu", weights_only=True)
        rank = lookup(method)
        arr = rank(x)
        correct = success(arr, y)
        cache = {}
        rows = []
        elapsed = 0.0
        if name == "fixed_ida":
            correct = success(np.zeros_like(arr), y)
        for start, state, lower, truth in zip(starts, states, x[:, 18].max(1), dist):
            t0 = perf_counter()
            seq, exp = traverse(
                lib,
                state,
                int(lower),
                a.limit,
                rank,
                cache,
                order_children=(name != "fixed_ida"),
            )
            elapsed += perf_counter() - t0
            sample = {
                "id": start["id"],
                "optimal_distance": int(truth),
                "expansions": exp,
                "solved": seq is not None,
            }
            if seq is not None:
                assert len(seq) == truth and replay_stickers(
                    start["scramble_moves"] + list(seq)
                )
                sample["prefix"] = list(seq)
                if a.full and name == "graph":
                    r = search(
                        tuple(start["scramble_moves"]) + seq,
                        oracle,
                        PolicyScore(),
                        rule=True,
                        beam=1,
                        variants=1,
                        fixed_cross="D",
                    )
                    complete = list(seq) + r["moves"]
                    assert np.array_equal(
                        apply(GOAL, start["scramble_moves"] + complete), GOAL
                    )
                    full.append(
                        {
                            "id": start["id"],
                            "scramble": start["scramble"],
                            "opening": display(seq),
                            "remaining_instructions": r["instructions"],
                            "full_solution": display(complete),
                            "verified": True,
                        }
                    )
            rows.append(sample)
        by_method[name] = {"correct": correct, "rows": rows}
        exp = np.array([r["expansions"] for r in rows])
        metrics[name] = {
            "search_seconds": elapsed,
            "next_optimal": float(correct.mean()),
            "next_optimal_count": int(sum(correct)),
            "depth8plus": float(correct[dist >= 8].mean()),
            "any_optimal_within_top3": float(
                np.take_along_axis(
                    y, np.argsort(-arr, axis=1, kind="stable")[:, :3], axis=1
                )
                .any(1)
                .mean()
            ),
            "search_at": {
                str(k): sum(r["solved"] and r["expansions"] <= k for r in rows)
                for k in [16, 32, 64, 96, 128, 256]
                if k <= a.limit
            },
            "median_censored_expansions": float(np.median(exp)),
        }
        if name == "fixed_ida":
            arr = np.zeros_like(arr)
            metrics[name]["any_optimal_within_top3"] = float(y[:, :3].any(1).mean())
        print(name, metrics[name], flush=True)
    if oracle:
        oracle.close()
    pair = {}
    for name in methods:
        if name == "graph":
            continue
        diff = by_method["graph"]["correct"].astype(int) - by_method[name][
            "correct"
        ].astype(int)
        pair[name] = {
            "first_turn_diff": float(diff.mean()),
            "first_turn_ci": bound_interval(diff),
        }
        for k in [16, 32, 64, 96, 128, 256]:
            if k > a.limit:
                continue
            outcomes = lambda n: np.array(
                [
                    int(r["solved"] and r["expansions"] <= k)
                    for r in by_method[n]["rows"]
                ]
            )
            d = outcomes("graph") - outcomes(name)
            pair[name][f"budget_{k}"] = {
                "delta": float(d.mean()),
                "ci": bound_interval(d),
            }
    summary = {
        "task": "D cross plus DFR corner and FR edge, 240 official 3x3 scrambles",
        "method": metrics,
        "paired_graph_minus": pair,
        "pdb_weight_grid": grid,
        "validation_accuracy_for_pdb_weights": vals,
        "chosen_classical_tie_weight": methods["tuned_pdb"],
        "test_count": len(starts),
        "optimal_distance_histogram": np.bincount(dist).tolist(),
        "expansion_cap": a.limit,
        "replay_count": len(full),
    }
    tag = "" if a.full else "_opening"
    (a.out / f"summary{tag}.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (a.out / f"per_start{tag}.jsonl").open("w") as out:
        for ni, r in enumerate(starts):
            out.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "scramble": r["scramble"],
                        "methods": {
                            name: {
                                "optimal_next": bool(v["correct"][ni]),
                                **v["rows"][ni],
                            }
                            for name, v in by_method.items()
                        },
                    }
                )
                + "\n"
            )
    if a.full:
        (a.out / "full_plans.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for r in full)
        )


if __name__ == "__main__":
    import sys

    if "--solve" in sys.argv:
        live()
    else:
        main()
