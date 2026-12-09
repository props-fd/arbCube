"""Delay cross-color pruning by a single stage under the frozen normalized loss."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from mean_search import ROOT, HERE, mean_rank, open_guide
from benchmark import load_rows, result
from cube import GOAL, display
from planner import Oracle, search

sys.path.insert(0, str(ROOT / "assessment"))
from human_judge import load, score

MODELS = ("cubie", "tree")


def generate(model, manifest, output, colors):
    choices = json.loads((HERE / "frozen.json").read_text())["settings"]
    settings = choices["tree" if model in {"tree", "piece_tree"} else "graph"]
    stage = settings["stage_weight"]
    rho = 0.2
    rank = mean_rank(settings["compactness"], stage, rho)
    oracle = Oracle()
    guide = open_guide(model)
    output.parent.mkdir(exist_ok=True, parents=True)
    temp = output.with_suffix(".part")
    try:
        oracle.many([])
        guide.add([GOAL])
        with temp.open("w") as out:
            for r in load_rows(manifest):
                scramble = r["scramble_moves"]
                base = {k: r[k] for k in ["id", "competition_id", "scramble_moves", "solver"] if k in r}
                base["scramble"] = display(scramble)
                for lookahead in colors:
                    guide.cache.clear()
                    started = time.perf_counter()
                    plan = search(scramble, oracle, guide, beam=3, variants=2, stage_weight=stage,
                                  rank_branch=rank, cross_lookahead=lookahead)
                    method = ("lookahead_" if lookahead else "mean_") + model
                    rec = result(base, method, plan, started)
                    rec.update(compactness=settings["compactness"], cross_lookahead=lookahead)
                    out.write(json.dumps(rec, separators=(",", ":")) + "\n")
        temp.replace(output)
    finally:
        oracle.close()
        if hasattr(guide, "close"):
            guide.close()


def select():
    """Both models use the same lookahead structure if the cubie dev result wins."""
    records = {}
    for model in MODELS:
        path = HERE / f"lookahead_development_{model}.jsonl"
        records[model] = load_rows(path)
    dev = load_rows(ROOT / "assessment/human_development.jsonl")
    ids = {r["id"] for r in dev}
    assert len(ids) == 24
    judge = load(ROOT / "assessment/results/style_judge.pt")
    result = {}
    for model, rows in records.items():
        for lookahead in (False, True):
            subset = [r for r in rows if r["cross_lookahead"] == lookahead]
            assert {r["id"] for r in subset} == ids and len(subset) == len(ids)
            name = subset[0]["method"]
            result[name] = dict(
                emitted_style=float(np.mean([score(judge, r["scramble_moves"], r["moves"]) for r in subset])),
                htm=float(np.mean([r["htm"] for r in subset])),
                candidates=float(np.mean([r["candidate_count"] for r in subset])),
                median_s=float(np.median([r["timing_s"] for r in subset])))
    choose = result["lookahead_cubie"]["emitted_style"] > result["mean_cubie"]["emitted_style"]
    result["selected_lookahead"] = bool(choose)
    result["selection"] = "Keep one candidate per color until pair 1 if the cubie policy improves mean emitted style on the 24 development scrambles. Apply the same search to the feature comparator."
    (HERE / "lookahead_selection.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--select", action="store_true")
    p.add_argument("--model", choices=(*MODELS, "piece_tree", "extended", "rewired_extended"))
    p.add_argument("--develop", action="store_true")
    p.add_argument("--manifest", type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.select:
        select()
    elif args.develop and args.model in MODELS:
        generate(args.model, ROOT / "assessment/human_development.jsonl", HERE / f"lookahead_development_{args.model}.jsonl", (False, True))
    elif args.manifest and args.out and args.model:
        selection = json.loads((HERE / "lookahead_selection.json").read_text())
        if not selection["selected_lookahead"]:
            raise SystemExit("The new cross-pruning rule did not improve the graph on development.")
        generate(args.model, args.manifest, args.out, (True,))
    else:
        p.error("Use --select, --develop --model, or --model --manifest --out.")
