"""Rank exact extended-cross search with compact tables and return complete verified cube solves."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from observations import HERE, ROOT, TRANS, GOAL_S, load, observe
from packing import masks
from evaluate_relations import selected, network, model_rank
from classical import rule
from cube import GOAL, parse, display, apply
from engine import from_moves, replay_stickers
from planner import Oracle, PolicyScore, search


def solve_opening(lib, state, ranker, limit=8192, value_info=None):
    count = 0
    cache = {}

    def info(st):
        k = st.tobytes()
        if k not in cache:
            if value_info is None:
                obs = observe(lib, [st])
                cache[k] = (obs[0, :, 6], np.argsort(-ranker(st, obs), kind="stable"))
            else:
                bounds, cost = value_info(st)
                cache[k] = (bounds, np.argsort(cost, kind="stable"))
        return cache[k]

    def dfs(st, left, previous):
        nonlocal count
        if np.array_equal(st, GOAL_S):
            return ()
        if not left or count >= limit:
            return None
        lo, candidates = info(st)
        count += 1
        for m in candidates:
            face = m // 3
            if (
                face == previous
                or (previous >= 3 and face == previous - 3)
                or lo[m] >= left
            ):
                continue
            child = TRANS[np.arange(6), m, st]
            suffix = dfs(child, left - 1, face)
            if suffix is not None:
                return (int(m),) + suffix
        return None

    if np.array_equal(state, GOAL_S):
        return (), 0
    bound = 1 + int(info(state)[0].min())
    for left in range(bound, 17):
        result = dfs(state, left, -1)
        if result is not None:
            return result, count
        if count >= limit:
            raise RuntimeError(f"Opening search hit {limit} expansions")
    raise ValueError("No opening found")


def full(scramble, prefix, oracle):
    assert replay_stickers(scramble + list(prefix))
    tail = search(
        tuple(scramble) + prefix,
        oracle,
        PolicyScore(),
        rule=True,
        beam=1,
        variants=1,
        fixed_cross="D",
    )["moves"]
    seq = list(prefix) + tail
    if not np.array_equal(apply(GOAL, scramble + seq), GOAL):
        raise AssertionError("Full replay failed")
    return dict(
        prefix=display(prefix),
        opening_turns=len(prefix),
        solution=display(seq),
        turns=len(seq),
        verified=True,
    )


def main(a):
    torch.set_num_threads(1)
    names = a.methods if a.solve is None else a.methods[:1]
    needs_direct = any(not name.startswith("v_") for name in names)
    choice = selected(a.out) if needs_direct else {}
    lib = load() if needs_direct else None
    cls = (
        json.loads((a.out / "classic.json").read_text()) if "classical" in names else {}
    )

    rankers = {}
    value_obs = {}
    from evaluate_values import ValueNet, net_scores, state_observations, tables

    tabs = tables() if any(name.startswith("v_") for name in names) else None
    for k in names:
        if k.startswith("v_"):
            ck = torch.load(
                a.out / f"{k}-24-116.pt", weights_only=True, map_location="cpu"
            )
            net = ValueNet(k, ck["width"])
            net.load_state_dict(ck["state"])
            net.eval()

            def rank_value(st, net=net):
                child = TRANS[np.arange(6), np.arange(18)[:, None], st[None, :]]
                x = state_observations(child, tabs)
                return x[:, 27:].max(1), net_scores(net, x)

            value_obs[k] = rank_value
            rankers[k] = None
        elif k == "classical":
            rankers[k] = lambda st, x: rule(x, cls["w"], cls["beta"])[0]
        else:
            net = network(a.out, choice[k])
            packed = k.startswith("conflict")
            rankers[k] = lambda st, x, net=net, packed=packed: model_rank(
                net, x, masks(lib, [st]) if packed else None
            )[0]
    if a.solve is None:
        rows = [
            json.loads(t)
            for t in (ROOT / "data/wca_benchmark.jsonl").read_text().splitlines()
        ]
        gold = np.load(a.labels / "official-labels.npz")["d"]
    else:
        moves = list(parse(a.solve))
        rows = [dict(id="live", scramble_moves=moves, scramble=display(moves))]
        gold = [None]
    oracle = Oracle()
    allrows = []
    try:
        for r, d in zip(rows, gold):
            sequ = r["scramble_moves"]
            st = from_moves(sequ)
            plans = {}
            for k, rank in rankers.items():
                opened, expanded = solve_opening(
                    lib, st, rank, a.limit, value_obs.get(k)
                )
                if d is not None:
                    assert len(opened) == d
                plan = full(sequ, opened, oracle)
                plans[k] = dict(expanded=expanded, **plan)
            allrows.append(dict(id=r["id"], scramble=r["scramble"], methods=plans))
            if len(allrows) % 30 == 0:
                print(len(allrows), "completed", flush=True)
    finally:
        oracle.close()
    if a.solve is not None:
        print(json.dumps(allrows[0]))
        return
    summary = {
        k: dict(
            solved=len(rows),
            mean_turns=float(np.mean([r["methods"][k]["turns"] for r in allrows])),
            mean_expansions=float(
                np.mean([r["methods"][k]["expanded"] for r in allrows])
            ),
            within_64=sum(r["methods"][k]["expanded"] <= 64 for r in allrows),
            within_128=sum(r["methods"][k]["expanded"] <= 128 for r in allrows),
        )
        for k in names
    }
    (a.out / (a.prefix + "full_plans.jsonl")).write_text(
        "".join(json.dumps(x, separators=(",", ":")) + "\n" for x in allrows)
    )
    (a.out / (a.prefix + "full_summary.json")).write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--prefix", default="")
    p.add_argument("--labels", type=Path)
    p.add_argument("--methods", nargs="+", default=["graph", "classical", "shared"])
    p.add_argument("--solve")
    p.add_argument("--limit", type=int, default=8192)
    with threadpool_limits(limits=1):
        main(p.parse_args())
