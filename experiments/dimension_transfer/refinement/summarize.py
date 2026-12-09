"""Aggregate the 320 subword trials with parent-level paired comparisons."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METHODS = ("table", "stickers", "gnn", "linear")


def report(directory):
    with gzip.open(directory / "paths.jsonl.gz", "rt") as f:
        parents = [json.loads(s) for s in f]
    assert len(parents) == len({r["start_sha256"] for r in parents}) == 32
    rng = np.random.default_rng(749305)
    groups = defaultdict(list)
    for parent in parents:
        groups[(parent["dimension"], parent["walk_length"])].append(parent)
    strata = []
    for (d, depth), rs in groups.items():
        strata.append(
            {
                "dimension": d,
                "walk_length": depth,
                "n": len(rs),
                "original_mean": float(np.mean([r["original_length"] for r in rs])),
                "simplified_mean": float(np.mean([r["simplified_length"] for r in rs])),
                "mean_savings": {
                    m: float(np.mean([r["methods"][m]["saved_after_simplification"] for r in rs]))
                    for m in METHODS
                },
            }
        )
    paired = {}
    for m in ("table", "stickers", "linear"):
        mean = []
        boot = []
        diffs = []
        for rs in groups.values():
            values = [
                r["methods"]["gnn"]["saved_after_simplification"]
                - r["methods"][m]["saved_after_simplification"]
                for r in rs
            ]
            mean.append(np.mean(values))
            boot.append(rng.choice(values, size=(20000, len(rs)), replace=True).mean(1))
            diffs.extend(values)
        paired["gnn_minus_" + m] = {
            "mean_extra_turns_saved": float(np.mean(mean)),
            "ci95": np.quantile(np.mean(boot, 0), [0.025, 0.975]).tolist(),
            "parent_wins": sum(x > 0 for x in diffs),
            "parent_losses": sum(x < 0 for x in diffs),
            "parent_ties": sum(x == 0 for x in diffs),
        }
    totals = {}
    records = [w for r in parents for w in r["windows"]]
    example = None
    for k in METHODS:
        savings = [r["methods"][k]["saved_after_simplification"] for r in parents]
        totals[k] = {
            "sum_savings": sum(savings),
            "parent_mean_turns_saved": float(np.mean(savings)),
            "parent_median_turns_saved": float(np.median(savings)),
            "parents_improved": sum(s > 0 for s in savings),
            "windows_improved": sum(w["selected"][k]["saved"] > 0 for w in records),
            "savings_counts": dict(sorted(Counter(w["selected"][k]["saved"] for w in records).items())),
        }
        if k != "table":
            for kind in ("plain", "with_two_turn_finish"):
                hits = [w["policies"][k][kind] for w in records if w["policies"][k][kind] is not None]
                totals[k][kind] = {
                    "colored_solutions": len(hits),
                    "full_permutation_matches": sum(r["same_permutation"] for r in hits),
                    "total_savings_if_used_alone": sum(
                        8 - r["length"] for r in hits if r["same_permutation"]
                    ),
                }
    # First example among maximal gain over table-only selection; descriptive, after evaluation.
    choices = [
        (w["selected"]["gnn"]["saved"] - w["selected"]["table"]["saved"], r, w)
        for r in parents
        for w in r["windows"]
    ]
    extra, r, w = max(choices, key=lambda x: x[0])
    example = {
        "dimension": r["dimension"],
        "walk_length": r["walk_length"],
        "parent": r["start_sha256"],
        "parent_original_turns": r["original_length"],
        "parent_simple_turns": r["simplified_length"],
        "parent_gnn_turns": r["methods"]["gnn"]["length"],
        "offset": w["offset"],
        "original": w["original"],
        "gnn_replacement": w["selected"]["gnn"]["word"],
        "extra_savings_over_table": extra,
        "linear_word": w["selected"]["linear"]["word"],
        "sticker_word": w["selected"]["stickers"]["word"],
    }
    ans = {
        "parents": len(parents),
        "windows": len(records),
        "original_turns": sum(r["original_length"] for r in parents),
        "simplified_turns": sum(r["simplified_length"] for r in parents),
        "strata": strata,
        "totals": totals,
        "paired_stratified_parent_bootstrap": paired,
        "example": example,
    }
    # A plain-text complete deep path is convenient to inspect without decompressing JSONL.
    deep = next(
        r
        for r in parents
        if r["dimension"] == 5
        and r["walk_length"] == 80
        and r["methods"]["gnn"]["saved_after_simplification"] > 0
    )
    body = [
        f"5D parent {deep['start_sha256']}",
        f"Scramble ({deep['walk_length']} quarter turns)",
        deep["scramble"],
        f"Full starting color state ({len(deep['start'])} stickers)",
        deep["start"],
        f"Complete refined solution ({deep['methods']['gnn']['length']} quarter turns)",
    ]
    moves = deep["methods"]["gnn"]["solution"].split()
    body += [" ".join(moves[start : start + 24]) for start in range(0, len(moves), 24)]
    (directory / "example_5d.txt").write_text("\n".join(body) + "\n")
    ans["example_full_5d"] = {
        "start_sha256": deep["start_sha256"],
        "original_turns": deep["original_length"],
        "simplified_turns": deep["simplified_length"],
        "final_turns": len(moves),
    }
    (directory / "summary.json").write_text(json.dumps(ans, indent=2) + "\n")
    return ans


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "results")
    r = report(p.parse_args().out)
    print(json.dumps(r, indent=2))
