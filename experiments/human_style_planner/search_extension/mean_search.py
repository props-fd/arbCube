"""Benchmark mean prefix surprisal using the original legal search and human policies."""

import argparse
import json
from pathlib import Path
import sys
import time

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "solver"))
from benchmark import load_rows, result
from cube import GOAL, HOLDS, display
from planner import Oracle, PolicyScore, search
from tree_control import BoostedScore


def mean_rank(compactness, stage_weight, remaining_coefficient):
    """Return an objective in mean negative log probability plus a per-move cost."""
    def rank(branch):
        length = len(branch.moves)
        count = length + int(length > 0 and bool(HOLDS[branch.cross]))
        average = (branch.nll + stage_weight * branch.stage_nll) / max(1, count)
        projected_length = length + remaining_coefficient * branch.remaining
        return average + compactness * projected_length
    return rank


def open_guide(model):
    if model in {"tree", "piece_tree"}:
        return BoostedScore(family="cubie" if model == "piece_tree" else "sticker")
    names = {"graph": "history_graph", "self": "history_self",
             "cubie": "cubie_graph", "rewired": "cubie_rewired",
             "ensemble": "cubie_graph_ensemble", "rewired_ensemble": "cubie_rewired_ensemble",
             "extended": "cubie_graph_extended", "rewired_extended": "cubie_rewired_extended"}
    checkpoint = ROOT / "model" / "checkpoints" / f"{names[model]}.pt"
    return PolicyScore(checkpoint)


def setting_name(compactness, stage_weight):
    return f"length={compactness:g},stage={stage_weight:g}"


def run(args):
    protocol = json.loads((HERE / "protocol.json").read_text())
    if args.develop:
        manifest = ROOT / protocol["development_manifest"]
        settings = [(c, g) for c in protocol["compactness_grid"] for g in protocol["stage_grid"]]
        if args.model not in {"graph", "tree"}:
            raise ValueError("The parameter-matched self model inherits the graph development setting.")
    else:
        manifest = args.manifest
        frozen = json.loads((HERE / "frozen.json").read_text())
        inherited = (args.model if args.model in frozen["settings"] else
                     "tree" if args.model == "piece_tree" else "graph")
        selected = frozen["settings"][inherited]
        settings = [(selected["compactness"], selected["stage_weight"])]
    width = protocol["width"]
    variants = protocol["variants"]
    rho = protocol["remaining_coefficient"]
    torch.set_num_threads(1)
    guide = open_guide(args.model)
    oracle = Oracle()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    try:
        guide.add([GOAL])
        oracle.many([])
        temporary = args.out.with_suffix(".part")
        with temporary.open("w") as handle:
            for case in load_rows(manifest):
                scramble = case["scramble_moves"]
                base = {k: case[k] for k in ["id", "competition_id", "scramble_moves", "solver"] if k in case}
                base["scramble"] = display(scramble)
                for c, stage in settings:
                    guide.cache.clear()
                    start = time.perf_counter()
                    plan = search(scramble, oracle, guide, beam=width, variants=variants,
                                  stage_weight=stage, rank_branch=mean_rank(c, stage, rho))
                    row = result(base, f"mean_{args.model}", plan, start)
                    row.update(compactness=c, setting=setting_name(c, stage))
                    handle.write(json.dumps(row, separators=(",", ":")) + "\n")
                handle.flush()
        temporary.replace(args.out)
    finally:
        oracle.close()
        if hasattr(guide, "close"):
            guide.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--develop", action="store_true")
    src.add_argument("--manifest", type=Path)
    p.add_argument("--model", choices=("graph", "self", "tree", "cubie", "rewired", "piece_tree", "extended", "rewired_extended"), required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
