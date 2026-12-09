"""Compare full sequence lengths after solving a cross or an extended cross optimally."""

import json
import sys
import numpy as np
from engine import HERE, replay_stickers
from cube import GOAL, apply, display
from planner import Oracle, PolicyScore, search
from evaluate import bound_interval

sys.path.insert(0, str(HERE.parent / "cross_search"))
from cross_paths import candidates


def main():
    starts = [
        json.loads(s)
        for s in (HERE.parent / "data/wca_benchmark.jsonl").read_text().splitlines()
    ]
    rows = [
        json.loads(s)
        for s in (HERE / "results/per_start.jsonl").read_text().splitlines()
    ]
    oracle = Oracle()
    cache = {}
    plans = []
    groups = {}
    try:
        for row, start in zip(rows, starts):
            assert row["id"] == start["id"]
            scr = start["scramble_moves"]
            openings = {
                name: result["prefix"]
                for name, result in row["methods"].items()
                if result["solved"]
            }
            openings["shortest_cross"] = list(candidates(scr, "D", 1)[0])
            record = {"id": row["id"], "scramble": start["scramble"], "solutions": {}}
            for name, prefix in openings.items():
                key = (row["id"], tuple(prefix))
                if key not in cache:
                    r = search(
                        tuple(scr + prefix),
                        oracle,
                        PolicyScore(),
                        rule=True,
                        beam=1,
                        variants=1,
                        fixed_cross="D",
                    )
                    whole = prefix + r["moves"]
                    assert np.array_equal(apply(GOAL, scr + whole), GOAL)
                    assert name == "shortest_cross" or replay_stickers(scr + prefix)
                    cache[key] = {
                        "prefix": display(prefix),
                        "moves": display(whole),
                        "turns": len(whole),
                    }
                record["solutions"][name] = cache[key]
                groups.setdefault(name, []).append(cache[key]["turns"])
            plans.append(record)
    finally:
        oracle.close()
    (HERE / "results/whole_solve_plans.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in plans)
    )
    scored = {
        k: {
            "solved": len(v),
            "mean_turns": float(np.mean(v)),
            "median_turns": float(np.median(v)),
        }
        for k, v in groups.items()
    }
    pairs = {}
    for name in groups:
        rows = [
            r["solutions"]
            for r in plans
            if "graph" in r["solutions"] and name in r["solutions"]
        ]
        diffs = np.array([r["graph"]["turns"] - r[name]["turns"] for r in rows])
        pairs[name] = {
            "n": len(rows),
            "delta": float(diffs.mean()),
            "ci": bound_interval(diffs),
        }
    result = {
        "fixed_cross": "D",
        "verified_all": True,
        "full": scored,
        "graph_minus_turns": pairs,
    }
    (HERE / "results/whole_solve.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    main()
