"""Measure full-plan style and length, and compare competing rankers on identical starts."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from full_plans import HERE, ROOT, jsonlines, verify, load, score, canonical, torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE/"guided")
    a = p.parse_args()
    torch.set_num_threads(1)
    cases = jsonlines(ROOT/"data/wca_benchmark.jsonl")
    assert len({r["competition_id"] for r in cases}) == len(cases)
    judge = load(ROOT/"assessment/results/style_judge.pt")
    graph = "physical"
    paths = {name:a.out/(name+".jsonl") for name in ("original","physical","rewired","ngram","tree_counts","tree_context","effects_physical","effects_tree","partners","false_partners","partner_base")}
    paths["rule"] = ROOT/"extension_benchmark/original/results/rule.jsonl"
    paths["fixed_prior"] = ROOT/"cross_search/results/combined_prior.jsonl"
    paths["previous_single"] = ROOT/"cross_search/results/combined_piece.jsonl"
    paths["matched_rerank"] = HERE/"results/physical.jsonl"
    rng = np.random.default_rng(224013)
    draws = rng.integers(0,len(cases),size=(5000,len(cases)))
    rows,summary = {},{}
    cached = {}
    for arm,path in paths.items():
        plans = jsonlines(path)
        assert [p["id"] for p in plans] == [c["id"] for c in cases]
        rows[arm] = data = []
        for c,plan in zip(cases, plans):
            assert c["scramble_moves"]==plan["scramble_moves"]
            verify(c["scramble_moves"], plan)
            key = (c["id"], tuple(plan["moves"]))
            if key not in cached:
                cached[key] = score(judge,c["scramble_moves"],canonical(plan["moves"]))
            data.append(dict(arm=arm,id=c["id"],turns=len(plan["moves"]),style=cached[key],
                             steps=len(plan["instructions"]),warm_s=plan["timing_s"]))
        timings = [x["warm_s"] for x in data]
        summary[arm] = dict(solved=len(data),mean_turns=float(np.mean([x["turns"] for x in data])),
                            mean_style=float(np.mean([x["style"] for x in data])),
                            max_steps=max(x["steps"] for x in data),median_warm_s=float(np.median(timings)),
                            p95_warm_s=float(np.quantile(timings,.95)),under_15s=sum(t<15. for t in timings))
    def paired_with(reference, controls):
        comparisons = {}
        for arm in controls:
            if arm == reference:
                continue
            results = {}
            for metric in ("turns","style"):
                delta = np.array([left[metric]-right[metric]
                                  for left,right in zip(rows[reference],rows[arm])])
                bounds = np.quantile(delta[draws].mean(axis=1), [.025,.975])
                results[metric] = [float(delta.mean()), *bounds.tolist()]
            comparisons[arm] = results
        return comparisons

    paired = paired_with(graph, rows)
    effect_comparison = paired_with("effects_physical", ("physical","effects_tree"))
    partner_comparison = paired_with("partners", ("false_partners","partner_base","tree_counts"))
    with (a.out/"per_start.csv").open("w") as f:
        w = csv.DictWriter(f,fieldnames=rows[graph][0].keys())
        w.writeheader()
        for rs in rows.values():
            w.writerows(rs)
    (a.out/"summary.json").write_text(json.dumps(dict(models=summary,physical_minus_other=paired,
                                                      effects_physical_minus_other=effect_comparison,
                                                      partners_minus_other=partner_comparison),indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()

