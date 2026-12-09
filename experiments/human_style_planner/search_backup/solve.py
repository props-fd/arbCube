"""Use bounded iterative deepening guided by the three-ply ranker; independently replay full solves."""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from assess import HERE, make_scores
from features import build as build_tree, trees

sys.path.insert(0, str(HERE.parent / "cross_lookahead"))
import importlib.util

spec = importlib.util.spec_from_file_location(
    "archived_two_ply_search", HERE.parent / "cross_lookahead/search.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
from engine import build, from_moves, features, replay_stickers
from cube import GOAL, apply, parse, display
from planner import Oracle, PolicyScore, search
from evaluate import bound_interval


def ranker(kind, out):
    selected = json.loads((out / "summary.json").read_text())["selected"]
    net = make_scores(selected.get(kind, kind), out, "cpu")
    values = np.load(out / "leaf_values.npy")
    backend = build_tree()

    def rank(state, pattern):
        x = trees(backend, np.asarray([state]), values, 3).astype(np.float16)
        return net(x)

    return rank


def complete(seq, opening, oracle):
    assert replay_stickers(list(seq) + list(opening))
    rest = search(
        tuple(seq) + tuple(opening),
        oracle,
        PolicyScore(),
        rule=True,
        beam=1,
        variants=1,
        fixed_cross="D",
    )
    moves = list(opening) + rest["moves"]
    assert np.array_equal(apply(GOAL, list(seq) + moves), GOAL)
    return moves


def solve_one(text, out, method, budget):
    seq = list(parse(text))
    lib = build()
    rank = ranker(method, out)
    state = from_moves(seq)
    initial = int(features(lib, [state])[0, -1].max())
    open_, n = module.shortest(lib, state, initial, budget, rank, {})
    if open_ is None:
        raise RuntimeError(f"Expansion budget {budget} exhausted.")
    oracle = Oracle()
    try:
        moves = complete(seq, open_, oracle)
    finally:
        oracle.close()
    return dict(
        scramble=text,
        opening=display(open_),
        full_solution=display(moves),
        expanded=n,
        verified=True,
    )


def benchmark(args):
    data = np.load(args.cache / "official.npz")
    starts = [
        json.loads(l)
        for l in (HERE.parent / "data/wca_benchmark.jsonl").read_text().splitlines()
    ]
    split = data["s"]
    lib = build()
    oracle = Oracle()
    results = {}
    vectors = {}
    full = []
    try:
        for name in args.kinds:
            rank = ranker(name, args.out)
            cache = {}
            expanded = []
            elapsed = 0.0
            for i, (row, state, pat, depth) in enumerate(
                zip(starts, split, data["x"], data["d"])
            ):
                t = perf_counter()
                prefix, n = module.shortest(
                    lib, state, int(pat[18].max()), args.limit, rank, cache
                )
                elapsed += perf_counter() - t
                if prefix is None:
                    expanded.append(args.limit + 1)
                    continue
                assert len(prefix) == depth
                assert replay_stickers(row["scramble_moves"] + list(prefix))
                expanded.append(n)
                if name == "tree":
                    moves = complete(row["scramble_moves"], prefix, oracle)
                    full.append(
                        dict(
                            id=row["id"],
                            scramble=row["scramble"],
                            opening=display(prefix),
                            full_solution=display(moves),
                            verified=True,
                        )
                    )
            vectors[name] = np.array(expanded)
            results[name] = dict(
                n=len(expanded),
                budget=args.limit,
                complete=int((vectors[name] <= args.limit).sum()),
                solved_at={
                    str(k): int((vectors[name] <= k).sum())
                    for k in [8, 16, 32, 64, 128, 256]
                },
                seconds=elapsed,
                mean_expansions_capped=float(
                    np.minimum(vectors[name], args.limit).mean()
                ),
                unique_ranked_states=len(cache),
            )
            print(name, results[name], flush=True)
    finally:
        oracle.close()
    deltas = {}
    if "tree" in vectors:
        for k, v in vectors.items():
            d = (vectors["tree"] <= 32).astype(int) - (v <= 32).astype(int)
            deltas[k] = dict(gain=d.mean(), ci=bound_interval(d))
    (args.out / "search.json").write_text(
        json.dumps(
            dict(models=results, graph_minus_at_32=deltas, full_solutions=len(full)),
            indent=2,
        )
        + "\n"
    )
    (args.out / "full_plans.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in full)
    )
    with (args.out / "search.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["id", *vectors])
        w.writerows(
            [[r["id"], *[v[i] for v in vectors.values()]] for i, r in enumerate(starts)]
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument(
        "--kinds",
        nargs="+",
        default=["classical3", "flat", "shared", "sorted_shared", "tree"],
    )
    p.add_argument("--method", default="tree")
    p.add_argument("--limit", type=int, default=256)
    p.add_argument("--solve")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.solve is None:
        if a.cache is None:
            p.error("The benchmark requires --cache.")
        benchmark(a)
    else:
        print(json.dumps(solve_one(a.solve, a.out, a.method, a.limit)))


if __name__ == "__main__":
    main()
