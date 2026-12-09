"""Guide optimal extended-cross search with equal five-piece lower bounds, then solve every cube."""

import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from bank import HERE, ROOT, open_bank, features
from engine import GOAL_S, TRANS, from_moves, replay_stickers
from classical_witness import raw_bounds, heuristic, geometry
from score import load_models, graph_scores
from cube import GOAL, apply, display, parse
from planner import Oracle, PolicyScore, search


def calibrate(out):
    result = json.loads((out / "summary.json").read_text())
    classic = result["classical"]
    models, _ = load_models(out)
    scorers = {
        "classical": lambda x: heuristic(
            raw_bounds(x), classic["weight"], classic["beta"]
        ),
        "linear_classical": lambda x: geometry(x) @ np.array(classic["linear_weights"]),
    }
    weight_file = out.parent / "full_data_classical" / "results" / "weights.npz"
    if weight_file.is_file():
        with np.load(weight_file) as fit:
            full_weights = fit["selected"].copy()
        scorers["full_data_classical"] = lambda x: geometry(x) @ full_weights
    for name, model in models.items():
        scorers[name] = lambda x, model=model: graph_scores(model, x)
    return scorers


def solve(bank, start, rank, limit):
    cached = {}
    count = 0

    def info(st):
        k = st.tobytes()
        if k not in cached:
            x = features(bank, [st])
            lo = x[0, :, 0].max(-1)
            order = np.argsort(-rank(x)[0], kind="stable")
            cached[k] = (lo, order)
        return cached[k]

    def walk(st, remaining, previous):
        nonlocal count
        if np.array_equal(st, GOAL_S):
            return ()
        if remaining <= 0 or count >= limit:
            return None
        count += 1
        lower, order = info(st)
        for a in order:
            face = a // 3
            if (
                face == previous
                or (previous >= 3 and face == previous - 3)
                or lower[a] >= remaining
            ):
                continue
            ch = TRANS[np.arange(6), a, st]
            suffix = walk(ch, remaining - 1, face)
            if suffix is not None:
                return (int(a),) + suffix
        return None

    if np.array_equal(start, GOAL_S):
        return (), 0
    # From a nonterminal state, every route must start with a legal first turn.
    # One plus the minimum child lower bound is admissible, including when a child is solved.
    initial = 1 + int(info(start)[0].min())
    for depth in range(initial, 17):
        path = walk(start, depth, -1)
        if path is not None or count >= limit:
            return path, count
    return None, count


def complete(scramble, prefix, oracle):
    assert replay_stickers(scramble + list(prefix))
    r = search(
        tuple(scramble) + prefix,
        oracle,
        PolicyScore(),
        rule=True,
        beam=1,
        variants=1,
        fixed_cross="D",
    )
    moves = list(prefix) + r["moves"]
    assert np.array_equal(apply(GOAL, scramble + moves), GOAL)
    opening_steps = []
    if prefix:
        opening_steps.append(dict(kind="extended_cross", name="Down cross and front-right pair",
                                  moves=list(prefix), notation=display(prefix)))
    instructions = opening_steps + r["instructions"]
    assert [m for step in instructions for m in step["moves"]] == moves
    assert len(instructions) <= 10
    return dict(
        instructions=instructions,
        opening=display(prefix),
        full_solution=display(moves),
        turns=len(moves),
        verified=True,
    )


def main(a):
    bank = open_bank(a.cache)
    rankers = calibrate(a.out)
    torch.set_num_threads(1)
    oracle = Oracle()
    try:
        if a.solve is not None:
            seq = list(parse(a.solve))
            opening, expanded = solve(bank, from_moves(seq), rankers[a.method], a.limit)
            if opening is None:
                raise RuntimeError(f"Opening search exceeded {a.limit} expansions")
            print(
                json.dumps(
                    dict(
                        scramble=a.solve,
                        expanded=expanded,
                        **complete(seq, opening, oracle),
                    )
                )
            )
            return
        states = [
            json.loads(l)
            for l in (ROOT / "data/wca_benchmark.jsonl").read_text().splitlines()
        ]
        gold = np.load(a.cache / "official-labels.npz")
        reports = {}
        per = [
            {"id": r["id"], "scramble": r["scramble"], "methods": {}} for r in states
        ]
        for name, rank in rankers.items():
            turns = []
            visits = []
            elapsed = 0
            for i, (r, s, d) in enumerate(zip(states, gold["s"], gold["d"])):
                t = perf_counter()
                prefix, n = solve(bank, s, rank, a.limit)
                elapsed += perf_counter() - t
                assert prefix is not None and len(prefix) == d
                visits.append(n)
                plan = complete(r["scramble_moves"], prefix, oracle)
                turns.append(plan["turns"])
                per[i]["methods"][name] = {**plan, "expansions": n}
            reports[name] = dict(
                count=len(visits),
                mean_full_turns=float(np.mean(turns)),
                mean_expansions=float(np.mean(visits)),
                limits={
                    b: int(np.sum(np.array(visits) <= b))
                    for b in (8, 12, 16, 24, 32, 64, 256)
                },
                search_seconds=elapsed,
            )
            print(name, reports[name], flush=True)
        (a.out / "full_plans.jsonl").write_text(
            "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in per)
        )
        (a.out / "search.json").write_text(json.dumps(reports, indent=2) + "\n")
    finally:
        oracle.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--solve")
    p.add_argument("--method", default="graph")
    p.add_argument("--limit", type=int, default=1024)
    main(p.parse_args())
