"""Replay the continuations chosen by each architecture at held-out human cross endpoints."""

import argparse
import json
import gzip
from pathlib import Path
import numpy as np
from features import HERE, ROOT, cg
from analyze import direct_models


def main(a):
    d = np.load(a.data)
    t = d["split"] == 2
    v = d["split"] == 1
    models, _ = direct_models(a.out, d["label"][v])
    scores = {k: x["test"] for k, x in models.items()}
    if (a.out / "residual_selection.json").exists():
        for k in ("graph", "shared", "rewired", "flat"):
            scores["residual " + k] = np.load(a.out / f"residual_{k}_test.npy")
    lookup = {
        (str(i), int(st)): j
        for j, (i, st, obs) in enumerate(
            zip(d["id"][t], d["stage"][t], d["observed"][t])
        )
        if obs == 0
    }
    prior = ROOT / "pair_intent/results/pair_plans.jsonl"
    results = []
    for line in prior.read_text().splitlines():
        r = json.loads(line)
        idx = lookup[r["id"], r["stage"]]
        assert int(d["label"][t][idx]) == r["human_target"]
        offered = np.array(r["offered_pairs"])
        record = {
            "id": r["id"],
            "athlete": r["athlete"],
            "scramble": r["scramble"],
            "human_prefix": r["human_prefix"],
            "human_target": r["human_target"],
            "methods": {},
        }
        for name, p in scores.items():
            selected = int(offered[np.argmax(p[idx][offered])])
            suffix = r["continuations"][str(selected)]["generated_suffix"]
            full = r["human_prefix"] + suffix
            assert np.array_equal(cg.apply(cg.GOAL, r["scramble"] + full), cg.GOAL)
            record["methods"][name] = {
                "target": selected,
                "solved": True,
                "suffix": suffix,
            }
        results.append(record)
    summary = {
        name: {
            "matched": sum(
                r["methods"][name]["target"] == r["human_target"] for r in results
            ),
            "completed": len(results),
            "mean_generated_turns": float(
                np.mean([len(r["methods"][name]["suffix"]) for r in results])
            ),
        }
        for name in scores
    }
    summary["athlete_count"] = len({r["athlete"] for r in results})
    (a.out / "human_completions.json").write_text(json.dumps(summary, indent=2) + "\n")
    with gzip.open(a.out / "human_completions.jsonl.gz", "wt") as f:
        for r in results:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    main(p.parse_args())
