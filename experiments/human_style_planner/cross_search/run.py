"""Benchmark a legal beam with short, first-turn-diverse cross candidates."""
import argparse
import json
import sys
import time
from pathlib import Path
import torch
from cross_paths import CrossOracle, ROOT
from planner import PolicyScore, search
from tree_control import BoostedScore
from cube import GOAL
sys.path.insert(0,str(ROOT / "search_extension"))
from frame_prior import FixedFramePrior, make_frame_rank

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--method",choices=["short_piece","short_tree","combined_piece","combined_rewired","combined_tree","combined_piece_tree","combined_prior"],required=True)
    args=p.parse_args()
    torch.set_num_threads(1)
    if args.method in {"short_piece","combined_piece","combined_rewired"}:
        name = "cubie_rewired" if args.method == "combined_rewired" else "cubie_graph"
        guide = PolicyScore(ROOT / "model/checkpoints" / (name + ".pt"))
    elif args.method == "combined_prior":
        guide = None
    else:
        guide = BoostedScore(family="cubie" if args.method == "combined_piece_tree" else "sticker")
    combined = args.method.startswith("combined")
    rank, clear = (make_frame_rank(FixedFramePrior.load(), policy_weight=.5 if guide is not None else 0.)
                   if combined else (None, None))
    oracle=CrossOracle()
    try:
        oracle.many([])
        if guide: guide.add([GOAL])
        with args.out.open("w") as out:
            for line in args.manifest.read_text().splitlines():
                row=json.loads(line)
                if guide: guide.cache.clear()
                if clear: clear()
                tick=time.perf_counter()
                plan=search(row["scramble_moves"],oracle,guide,beta=8,beam=3,variants=2,
                            stage_weight=2 if args.method=="short_piece" else 0, rank_branch=rank if combined else None)
                rec=dict(id=row["id"],competition_id=row.get("competition_id"),scramble_moves=row["scramble_moves"],
                         method=args.method,timing_s=time.perf_counter()-tick,**plan)
                out.write(json.dumps(rec,separators=(",",":"))+"\n")
    finally:
        oracle.close()
        if hasattr(guide,"close"): guide.close()

if __name__=="__main__":main()
