"""Independently replay every stored whole-solve string and check its recorded exact reference."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
from prepare import HERE


def main(a):
    sys.path.insert(0, str(a.root / "solver"))
    from cube import GOAL, parse, apply

    result = {}
    for f in sorted(a.out.glob("*.jsonl")):
        solved = 0
        routes = 0
        for line in f.read_text().splitlines():
            row = json.loads(line)
            state = apply(GOAL, parse(row["scramble"]))
            g = row["grammar"]
            seqs = {}
            if "shortest_full_solution" in row:
                seqs["exact"] = row["shortest_full_solution"]
            if "optimal" in row:
                seqs["exact"] = row["optimal"]
            if "beam_solutions" in row:
                seqs.update(row["beam_solutions"])
            if "solutions" in row:
                seqs.update(row["solutions"])
            if "boosted_solution" in row:
                seqs["boost"] = row["boosted_solution"]
            for key, seq in seqs.items():
                if seq is None:
                    continue
                actions = parse(seq)
                assert all(
                    m < 6 and (m % 3 != 1 or g & (1 << (m // 3))) for m in actions
                )
                assert np.array_equal(apply(state, actions), GOAL)
                if key != "exact" and "exact" in seqs:
                    assert len(actions) >= len(parse(seqs["exact"]))
                solved += 1
            routes += 1
        result[f.name] = dict(instances=routes, verified_routes=solved)
    print(json.dumps(result, indent=2))
    (a.out / "route_audit.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--root", type=Path, default=HERE.parent)
    main(p.parse_args())
