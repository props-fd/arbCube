"""Score color-neutral goal selection, then execute complete solves on all 240 official starts."""

import argparse
import json
from pathlib import Path
from time import monotonic
import sys

import numpy as np
import torch
import joblib
from goals import (
    HERE,
    ROOT,
    FRAMES,
    MAP,
    INV,
    TARGET,
    GOAL,
    FACES,
    apply,
    parse,
    display,
    build,
    features,
    states,
    start_rows,
)
from fit import predict_net, geom_features, frozen_scores
from evaluate import traverse, lookup
from planner import Oracle, PolicyScore, search


def interval(v, groups):
    names, inv = np.unique(groups, return_inverse=True)
    rng = np.random.default_rng(7715)
    n = np.bincount(inv)
    s = np.bincount(inv, weights=v)
    vals = []
    for _ in range(12):
        draws = rng.integers(len(names), size=(400, len(names)))
        vals.extend(s[draws].sum(1) / n[draws].sum(1))
    return [float(v.mean()), *np.quantile(vals, [0.025, 0.975]).tolist()]


def choices(out, valid):
    weights = {}
    for kind in ["flat", "shared", "graph", "rewired"]:
        opts = []
        for f in out.glob(f"fit-{kind}-*.json"):
            record = json.loads(f.read_text())
            opts.append((record["best_mse"], f.name[4:-5]))
        if opts:
            weights[kind] = min(opts)[1]
    for kind in ["classical", "flat_mlp", "shared_mlp", "typed_graph", "typed_rewired"]:
        if (out / f"choice-{kind}.npz").exists():
            weights["tree_" + kind] = kind
    return weights


def select_easy(x):
    before = x[:, :, 18, :]
    # Tie breaker is the average of the 15 exact pattern distances.
    return before.max(-1) + 0.02 * before.mean(-1)


def report(out, cache):
    val = dict(np.load(cache / "validation.npz"))
    picked = choices(out, val)
    result = {"validation_choices": picked, "panels": {}}
    for key in ("large", "official"):
        z = dict(np.load(cache / f"{key}.npz"))
        d = z["d"].astype(int)
        scores = {
            name: np.load(out / f"choice-{code}.npz")[key]
            for name, code in picked.items()
        }
        scores["fixed_goal"] = np.broadcast_to(np.arange(24), (len(d), 24))
        scores["lower_bound"] = select_easy(z["x"])
        scores["oracle"] = d
        best = d.min(1)
        length = {name: d[np.arange(len(d)), s.argmin(1)] for name, s in scores.items()}
        hits = {name: (v == best).astype(float) for name, v in length.items()}
        p = {
            "n": len(d),
            "mean_oracle_turns": float(best.mean()),
            "models": {},
            "graph_minus": {},
        }
        for name, v in length.items():
            p["models"][name] = dict(
                optimal_target=float(hits[name].mean()),
                within_one=float((v <= best + 1).mean()),
                regret=float((v - best).mean()),
                opening_turns=float(v.mean()),
            )
            for graph in ("graph", "tree_typed_graph"):
                if graph in hits:
                    p["graph_minus"].setdefault(graph, {})[name] = interval(
                        hits[graph] - hits[name], z["competitions"]
                    )
        result["panels"][key] = p
        np.savez_compressed(
            out / f"decisions-{key}.npz",
            **{k: s.argmin(1) for k, s in scores.items()},
            oracle_lengths=d,
            ids=z["ids"],
        )
    (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        {
            k: round(v["optimal_target"], 4)
            for k, v in result["panels"]["large"]["models"].items()
        },
        flush=True,
    )
    return result


def full_plan(lib, oracle, scramble, slot, target, lookup_rank, cache):
    st = states(scramble)[slot]
    x = features(lib, [st])
    prefix, expanded = traverse(lib, st, int(x[0, 18].max()), 8192, lookup_rank, cache)
    if prefix is None:
        raise RuntimeError("Opening exceeded 8192 expansions")
    prefix = [int(MAP[slot, m]) for m in prefix]
    if target is not None:
        assert len(prefix) == target
    held = FRAMES[slot]
    reached = apply(GOAL, scramble + prefix)
    assert np.array_equal(reached[held[TARGET]], GOAL[held[TARGET]])
    cross = FACES[GOAL[held][4::9][3]]
    tail = search(
        tuple(scramble + prefix),
        oracle,
        PolicyScore(),
        rule=True,
        beam=1,
        variants=1,
        fixed_cross=cross,
    )["moves"]
    whole = prefix + list(tail)
    assert np.array_equal(apply(GOAL, scramble + whole), GOAL)
    return dict(
        goal=int(slot),
        cross=cross,
        prefix=display(prefix),
        solution=display(whole),
        turns=len(whole),
        opening_turns=len(prefix),
        expanded=int(expanded),
        verified=True,
    )


def full(out, cache):
    z = dict(np.load(out / "decisions-official.npz"))
    methods = [k for k in z if k not in ["ids", "oracle_lengths"]]
    starts = start_rows(ROOT / "data/wca_benchmark.jsonl")
    assert [r["id"] for r in starts] == z["ids"].tolist()
    lib = build()
    oracle = Oracle()
    rank = lookup(
        json.loads((ROOT / "cross_transfer/results/summary.json").read_text())[
            "chosen_classical_tie_weight"
        ]
    )
    cost = {k: [] for k in methods}
    memo = {}
    total = 0
    distinct_sequences = 0
    begin = monotonic()
    try:
        with (out / "full_plans.jsonl").open("w") as f:
            for i, r in enumerate(starts):
                plans = {}
                selected = {k: int(z[k][i]) for k in methods}
                for slot in sorted(set(selected.values())):
                    plans[slot] = full_plan(
                        lib,
                        oracle,
                        r["scramble_moves"],
                        slot,
                        int(z["oracle_lengths"][i, slot]),
                        rank,
                        memo,
                    )
                    total += 1
                distinct_sequences += len({plan["solution"] for plan in plans.values()})
                for k, slot in selected.items():
                    cost[k].append(plans[slot]["turns"])
                f.write(
                    json.dumps(
                        dict(
                            id=r["id"],
                            scramble=r["scramble"],
                            choices=selected,
                            plans=plans,
                        ),
                        separators=(",", ":"),
                    )
                    + "\n"
                )
    finally:
        oracle.close()
    values = {k: np.array(v) for k, v in cost.items()}
    summaries = {
        k: dict(solved=len(v), mean_turns=float(v.mean())) for k, v in values.items()
    }
    competitions = np.asarray([r["competition_id"] for r in starts])
    delta = (
        {
            k: interval(values["graph"] - v, competitions)
            for k, v in values.items()
        }
        if "graph" in values
        else {}
    )
    (out / "full_summary.json").write_text(
        json.dumps(
            dict(
                starts=len(starts),
                verified_scramble_goal_pairs=total,
                distinct_scramble_sequences=distinct_sequences,
                seconds=monotonic() - begin,
                models=summaries,
                graph_minus_turns=delta,
            ),
            indent=2,
        )
        + "\n"
    )
    print("Verified", total, "paths", summaries, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, help="Prepared evaluation panels")
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--full", action="store_true")
    p.add_argument("--solve")
    p.add_argument("--method", default="graph")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.solve is not None:
        scramble = list(parse(a.solve))
        if np.array_equal(apply(GOAL, scramble), GOAL):
            print(json.dumps(dict(solution="", prefix="", turns=0, verified=True)))
            return
        methods = json.loads((a.out / "metrics.json").read_text())["validation_choices"]
        lib = build()
        st = states(scramble)
        x = features(lib, st).reshape(1, 24, 19, 15)
        m = methods.get(a.method)
        if a.method == "lower_bound":
            g = select_easy(x)
        elif m is None:
            raise ValueError("Unknown goal-choice method")
        elif a.method.startswith("tree_"):
            xx = geom_features(x)
            if m != "classical":
                xx = np.concatenate([xx, frozen_scores(x, m)], -1)
            g = joblib.load(a.out / f"{m}.joblib").predict(xx[0])
        else:
            g = predict_net(a.out / f"{m}.pt", x)
        rank = lookup(
            json.loads((ROOT / "cross_transfer/results/summary.json").read_text())[
                "chosen_classical_tie_weight"
            ]
        )
        oracle = Oracle()
        try:
            print(
                json.dumps(
                    full_plan(lib, oracle, scramble, int(np.argmin(g)), None, rank, {})
                )
            )
        finally:
            oracle.close()
        return
    if a.cache is None:
        p.error("Evaluating the panels requires --cache.")
    report(a.out, a.cache)
    if a.full:
        full(a.out, a.cache)


if __name__ == "__main__":
    main()
