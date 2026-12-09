"""Search with two-ply guidance on complete solves and replay all returned moves."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from experiment import HERE, MODES, all_features
from engine import build, features, from_moves, GOAL_S, TRANS, replay_stickers
from evaluate import lookup, bound_interval
from planner import Oracle, PolicyScore, search
from cube import GOAL, apply, display, parse


def shortest(lib, start, initial_bound, limit, rank, cache):
    expanded = 0

    def visit(state, remaining, previous_face):
        nonlocal expanded
        if np.array_equal(state, GOAL_S):
            return ()
        if remaining == 0 or expanded >= limit:
            return None
        expanded += 1
        key = state.tobytes()
        if key not in cache:
            x = features(lib, [state])
            cache[key] = x[0, :18].max(1), np.argsort(-rank(state, x)[0], kind="stable")
        lower, order = cache[key]
        for move in order:
            m = int(move)
            face = m // 3
            if (
                face == previous_face
                or (previous_face >= 3 and face == previous_face - 3)
                or lower[m] >= remaining
            ):
                continue
            child = TRANS[np.arange(6), m, state]
            suffix = visit(child, remaining - 1, face)
            if suffix is not None:
                return (m,) + suffix
        return None

    for depth in range(initial_bound, 17):
        found = visit(start, depth, -1)
        if found is not None or expanded >= limit:
            return found, expanded
    return None, expanded


def ranker(lib, name, fit):
    checkpoint_dir = HERE.parent / "cross_transfer/results"
    if name == "tuned_pdb":
        method = json.loads((checkpoint_dir / "summary.json").read_text())[
            "chosen_classical_tie_weight"
        ]
    else:
        method = torch.load(
            checkpoint_dir / f"{name}.pt", map_location="cpu", weights_only=True
        )
    score = lookup(method)
    weights = np.array(fit[name]["weights"])

    def ranked(st, x):
        children = TRANS[np.arange(6)[None, :], np.arange(18)[:, None], st[None, :]]
        grandchildren = features(lib, children)
        return all_features(lib, st[None, :], score, (x, grandchildren)) @ weights

    return ranked


def solve_input(text, method, limit, out):
    scramble = list(parse(text))
    if limit < 1:
        raise ValueError("Expansion limit must be positive.")
    if np.array_equal(apply(GOAL, scramble), GOAL):
        return dict(
            scramble=text, opening="", full_solution="", verified=True, expansions=0
        )
    fit = json.loads((out / "summary.json").read_text())["models"]
    lib = build()
    start = from_moves(scramble)
    initial = int(features(lib, [start])[0, 18].max())
    prefix, spent = shortest(lib, start, initial, limit, ranker(lib, method, fit), {})
    if prefix is None:
        raise RuntimeError(
            f"No certified opening found within {limit} expanded states."
        )
    assert replay_stickers(scramble + list(prefix))
    oracle = Oracle()
    try:
        rest = search(
            tuple(scramble) + prefix,
            oracle,
            PolicyScore(),
            rule=True,
            beam=1,
            variants=1,
            fixed_cross="D",
        )
    finally:
        oracle.close()
    turns = list(prefix) + rest["moves"]
    assert np.array_equal(apply(GOAL, scramble + turns), GOAL)
    return dict(
        scramble=text,
        opening=display(prefix),
        full_solution=display(turns),
        verified=True,
        expansions=spent,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path)
    p.add_argument(
        "--solve", help="Return a verified complete solution to a new scramble."
    )
    p.add_argument("--method", choices=MODES, default="typed_graph")
    p.add_argument(
        "--limit", type=int, default=4096, help="Expansion cap for a new scramble."
    )
    p.add_argument("--out", default=HERE / "results", type=Path)
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.solve is not None:
        print(json.dumps(solve_input(a.solve, a.method, a.limit, a.out)))
        return
    if a.cache is None:
        p.error("The benchmark requires --cache.")
    data = np.load(a.cache / "official.npz")
    starts = [
        json.loads(l)
        for l in (HERE.parent / "data/wca_benchmark.jsonl").read_text().splitlines()
    ]
    fit = json.loads((a.out / "summary.json").read_text())["models"]
    lib = build()
    results = {}
    allrows = {}
    full = []
    oracle = Oracle()
    try:
        for name in MODES:
            ranked = ranker(lib, name, fit)
            expansions = []
            rows = []
            elapsed = 0
            ranking_cache = {}

            for row, state, x, truth in zip(starts, data["s"], data["x"], data["d"]):
                t = perf_counter()
                opening, n = shortest(
                    lib, state, int(x[18].max()), 256, ranked, ranking_cache
                )
                elapsed += perf_counter() - t
                assert (
                    opening is not None
                    and len(opening) == truth
                    and replay_stickers(row["scramble_moves"] + list(opening))
                )
                expansions.append(n)
                rows.append(
                    {"id": row["id"], "expanded": n, "prefix": display(opening)}
                )
                if name == "typed_graph":
                    r = search(
                        tuple(row["scramble_moves"]) + opening,
                        oracle,
                        PolicyScore(),
                        rule=True,
                        beam=1,
                        variants=1,
                        fixed_cross="D",
                    )
                    moves = list(opening) + r["moves"]
                    assert np.array_equal(
                        apply(GOAL, row["scramble_moves"] + moves), GOAL
                    )
                    full.append(
                        {
                            "id": row["id"],
                            "scramble": row["scramble"],
                            "opening": display(opening),
                            "full_solution": display(moves),
                            "verified": True,
                        }
                    )
            result = {
                "n": len(expansions),
                "avg_expansions": float(np.mean(expansions)),
                "median_expansions": float(np.median(expansions)),
                "search_seconds": elapsed,
                "cost_note": "each policy call considers 18 grandchildren sets",
                "solved_at": {
                    str(k): int(sum(n <= k for n in expansions))
                    for k in [8, 16, 32, 64, 128, 256]
                },
            }
            results[name] = result
            allrows[name] = rows
            print(name, result, flush=True)
    finally:
        oracle.close()
    intervals = {}
    graph = np.array([r["expanded"] for r in allrows["typed_graph"]])
    for name, rows in allrows.items():
        exp = np.array([r["expanded"] for r in rows])
        intervals[name] = {}
        for k in [16, 32, 64]:
            diff = (graph <= k).astype(int) - (exp <= k).astype(int)
            intervals[name][str(k)] = {
                "delta": float(diff.mean()),
                "ci": bound_interval(diff),
            }
    (a.out / "search.json").write_text(
        json.dumps(
            {
                "models": results,
                "pruning": "identical admissible four-piece database lower bound",
                "graph_minus": intervals,
            },
            indent=2,
        )
        + "\n"
    )
    with (a.out / "search_rows.jsonl").open("w") as f:
        for i, s in enumerate(starts):
            f.write(
                json.dumps(
                    {
                        "id": s["id"],
                        "scramble": s["scramble"],
                        "methods": {n: r[i] for n, r in allrows.items()},
                    }
                )
                + "\n"
            )
    (a.out / "full_plans.jsonl").write_text("".join(json.dumps(r) + "\n" for r in full))


if __name__ == "__main__":
    main()
