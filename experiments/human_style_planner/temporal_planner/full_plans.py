"""Build common CFOP candidate pools and compare frozen next-action policies as full-plan rankers."""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for folder in ("model", "cross_search", "solver", "assessment", "search_extension", "temporal_policy"):
    sys.path.insert(0, str(ROOT / folder))
from cross_paths import CrossOracle
from cube import FACES, GOAL, apply
from planner import search, viewed, walk
from verify_outputs import inspect
from human_judge import canonical, load, score
from analyze import display_moves
from trajectory import rollout, BOARD
from frame_prior import FixedFramePrior, make_frame_rank

ARMS = ("shortest", "fixed_prior", "ngram", "original", "physical", "rewired", "tree_counts", "tree_context")


def jsonlines(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def verify(start, plan):
    if not inspect({**plan, "scramble_moves": start}):
        raise ValueError("Failed stage or machine-frame replay")
    shown = canonical(display_moves(plan["instructions"]))
    if shown != canonical(plan["moves"]) or not np.array_equal(rollout(start, shown)[-1], BOARD.goal_color):
        raise ValueError("Displayed instructions failed independent replay")


def generate(starts, oracle, prior):
    prior_rank, clear = make_frame_rank(prior, policy_weight=0.)
    for row in starts:
        clear()
        tick = time.perf_counter()
        cases = {}
        for cross in FACES:
            # Each generator keeps three partial plans on one chosen cross color.
            for generator, rank in (("shortest", None), ("frequency", prior_rank)):
                plan = search(row["scramble_moves"], oracle, None, fixed_cross=cross, beam=3,
                              variants=2, rank_branch=rank)
                key = (cross, tuple(plan["moves"]))
                if key not in cases:
                    cases[key] = {**plan, "generated_by": []}
                cases[key]["generated_by"].append(generator)
        seconds = time.perf_counter() - tick
        for plan in cases.values():
            verify(row["scramble_moves"], plan)
        yield dict(id=row["id"], scramble_moves=row["scramble_moves"], candidates=list(cases.values()),
                   generation_seconds=seconds)


def events(row, plan):
    start = apply(GOAL, row["scramble_moves"])
    before, actions, _ = viewed(walk(start, plan["moves"]), plan["cross"], include_hold=True)
    previous = np.full((len(actions), 10), 27, dtype=np.int64)
    for i in range(1, min(11, len(actions))):
        previous[i:, -i] = actions[:-i]
    return np.asarray(before), previous, np.asarray(actions, dtype=np.int64)


def plan_cost(arm, length, seq_mean, policy_mean=None):
    if arm == "shortest":
        return float(length)
    if arm == "fixed_prior":
        return seq_mean + .005 * length
    # Same frozen weights as the published two-frame objective at a solved endpoint.
    return .5 * (seq_mean + policy_mean) + .005 * length


def select(rows, arm, policy, prior):
    choices = []
    totals = []
    for row in rows:
        tick = time.perf_counter()
        pool = row["candidates"]
        lengths = [len(p["moves"]) for p in pool]
        held = [None] * len(pool)
        if policy is not None:
            paths = [events(row, plan) for plan in pool]
            boards, history, actions = (np.concatenate(v) for v in zip(*paths))
            logp = policy.predict(boards, history)
            if logp.shape != (len(boards), 27) or not np.isfinite(logp).all():
                raise RuntimeError("Invalid action probabilities")
            costs = -logp[np.arange(len(boards)), actions]
            held = [float(v.mean()) for v in np.split(costs, np.cumsum([len(v[2]) for v in paths])[:-1])]
        scores = []
        for plan, length, mean in zip(pool, lengths, held):
            seq = 0. if arm == "shortest" else prior.path(tuple(plan["moves"])) / length
            scores.append(plan_cost(arm, length, seq, mean))
        index = min(range(len(pool)), key=lambda i: (scores[i], lengths[i], i))
        elapsed = time.perf_counter() - tick
        choices.append(index)
        totals.append(row["generation_seconds"] + elapsed)
    return choices, totals


def compare(rows, assets, out):
    from context_policy import ContextPolicy
    prior = FixedFramePrior.load()
    judge = load(ROOT / "assessment/results/style_judge.pt")
    metrics, records = {}, []
    judged = {}
    for arm in ARMS:
        policy = None if arm in ("shortest", "fixed_prior") else ContextPolicy(ROOT, assets, arm=arm)
        picks, times = select(rows, arm, policy, prior)
        if hasattr(policy, "close"):
            policy.close()
        del policy
        measures = []
        with (out / (arm + ".jsonl")).open("w") as f:
            for row, pick, seconds in zip(rows, picks, times):
                plan = row["candidates"][pick]
                key = (row["id"], tuple(plan["moves"]))
                if key not in judged:
                    judged[key] = score(judge, row["scramble_moves"], canonical(plan["moves"]))
                rec = dict(id=row["id"], arm=arm, pick=pick, htm=len(plan["moves"]), style=judged[key],
                           instructions=len(plan["instructions"]), warm_seconds=seconds)
                measures.append(rec)
                records.append(rec)
                f.write(json.dumps(dict(id=row["id"], scramble_moves=row["scramble_moves"],
                                        method=arm, timing_s=seconds, **plan), separators=(",", ":"))+"\n")
        metrics[arm] = dict(starts=len(measures), mean_turns=np.mean([r["htm"] for r in measures]),
                            mean_style=np.mean([r["style"] for r in measures]),
                            max_instructions=max(r["instructions"] for r in measures),
                            warm_median_s=float(np.median(times)), warm_p95_s=float(np.quantile(times,.95)),
                            under_2s=sum(t<2 for t in times), under_15s=sum(t<15 for t in times))
        print(arm, metrics[arm], flush=True)
    with (out / "per_start.csv").open("w") as f:
        wr = csv.DictWriter(f, fieldnames=records[0].keys()); wr.writeheader(); wr.writerows(records)
    n = len(rows)
    rng = np.random.default_rng(224013)
    samples = rng.integers(0, n, size=(5000,n))
    intervals = {}
    for other in ARMS:
        if other == "physical":
            continue
        changes = {}
        for metric in ("htm", "style"):
            left = np.array([r[metric] for r in records if r["arm"]=="physical"])
            right = np.array([r[metric] for r in records if r["arm"]==other])
            delta = left-right
            changes[metric] = [float(delta.mean()), *np.quantile(delta[samples].mean(1), [.025,.975]).tolist()]
        intervals[other] = changes
    summary = dict(starts=n, verified_candidates=sum(len(r["candidates"]) for r in rows),
                   mean_distinct_candidates=np.mean([len(r["candidates"]) for r in rows]),
                   arms=metrics, physical_minus_other=intervals)
    (out / "summary.json").write_text(json.dumps(summary,indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("generate","compare"))
    p.add_argument("--manifest", type=Path, default=ROOT/"data/wca_benchmark.jsonl")
    p.add_argument("--out", type=Path, default=HERE/"results")
    p.add_argument("--assets", type=Path, default=ROOT/"temporal_policy/results")
    args = p.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=True, parents=True)
    pool = args.out/"candidates.jsonl"
    starts = jsonlines(args.manifest)
    if len(set(r["id"] for r in starts)) != len(starts):
        raise ValueError("Duplicate scramble ID")
    if args.mode=="generate":
        oracle = CrossOracle()
        try:
            oracle.many([])
            working = pool.with_suffix(".partial")
            with working.open("w") as f:
                for i,row in enumerate(generate(starts, oracle, FixedFramePrior.load()),1):
                    f.write(json.dumps(row,separators=(",",":"))+"\n")
                    if i % 30 == 0:
                        print("Verified complete candidate pools", i, flush=True)
            working.replace(pool)
        finally:
            oracle.close()
    else:
        rows = jsonlines(pool)
        if [(r["id"],r["scramble_moves"]) for r in rows] != [(s["id"],s["scramble_moves"]) for s in starts]:
            raise ValueError("Manifest and candidate starts differ")
        compare(rows, args.assets, args.out)


if __name__ == "__main__":
    main()

