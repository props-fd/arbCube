"""Find whether any legal cross proposal starts with a person's observed first turn."""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "human_agreement"
sys.path.insert(0, str(ROOT / "solver"))
from cube import FACES, GOAL, apply
from planner import Oracle, build_stage


def coverage(refs, proposals, require_color=False):
    eligible = [r for r in refs if r["cross"] is not None] if require_color else refs
    if len(eligible) < 2:
        return None
    matched = [any(p["first_turn"] == r["first_turn"] and
                   (not require_color or p["cross"] == r["cross"]) for p in proposals)
               for r in eligible]
    return sum(matched) / len(matched)


def main():
    refs = defaultdict(list)
    for line in (HERE / "references.jsonl").read_text().splitlines():
        row=json.loads(line)
        refs[row["id"]].append(row)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded", action="store_true", help="Include the exact short-cross generator")
    args = parser.parse_args()
    if args.expanded:
        sys.path.insert(0, str(ROOT / "cross_search"))
        from cross_paths import CrossOracle
        oracle = CrossOracle()
    else:
        oracle = Oracle()
    rows=[]
    try:
        for line in (HERE / "starts.jsonl").read_text().splitlines():
            case=json.loads(line)
            scramble=case["scramble_moves"]
            start=apply(GOAL,scramble)
            offers=oracle.many([dict(cross=c,path=scramble,kind="cross",width=2) for c in FACES])
            proposals=[]
            for face, choices in zip(FACES,offers):
                for branch in choices:
                    moves=branch["moves"]
                    if not moves:
                        raise ValueError("A presolved cross needs the following stage to determine first turn")
                    end=apply(start,moves)
                    assert build_stage("cross",start,end,face,moves) is not None
                    proposals.append({"cross":face,"first_turn":moves[0]})
            group=refs[case["id"]]
            rows.append({"id":case["id"],"distinct_turns":len({p["first_turn"] for p in proposals}),
                         "opening_available":coverage(group,proposals),"opening_and_cross_available":coverage(group,proposals,True)})
    finally:
        oracle.close()
    res={}
    for k in ("distinct_turns","opening_available","opening_and_cross_available"):
        x=np.array([r[k] for r in rows if r[k] is not None])
        boot=np.random.default_rng(71893).choice(x,(10000,len(x)),replace=True).mean(1)
        res[k]=dict(starts=len(x),mean=x.mean(),interval=np.quantile(boot,[.025,.975]).tolist())
    (HERE/("expanded_candidates.json" if args.expanded else "cross_candidates.json")).write_text(json.dumps({"summary":res,"cases":rows},indent=2))
    print(res)


if __name__=="__main__":
    main()
