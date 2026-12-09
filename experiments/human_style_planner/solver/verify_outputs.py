"""Audit every serialized machine path, stage boundary, named case, and displayed turn."""

import argparse, json
from collections import Counter
from pathlib import Path
import numpy as np
from cube import GOAL, align, apply, parse
from planner import build_stage


def inspect(row):
    if not row.get("verified"):
        return False
    state = apply(GOAL, row["scramble_moves"])
    assert np.array_equal(apply(state, row["moves"]), GOAL)
    if not row["staged"]:
        return True
    instructions = row["instructions"]
    assert len(instructions) <= 10
    cross = row["cross"]
    staged = []
    for st in instructions:
        if st["kind"] == "rotation":
            continue
        end = apply(state, st["moves"])
        assert build_stage(st["kind"], state, end, cross, st["moves"]) == st
        assert np.array_equal(
            apply(align(state, cross), parse(st["notation"])), align(end, cross)
        )
        staged.extend(st["moves"])
        state = end
    assert staged == row["moves"] and np.array_equal(state, GOAL)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plans", nargs="+")
    a = parser.parse_args()
    counts = Counter()
    for filename in a.plans:
        for row in map(json.loads, Path(filename).read_text().splitlines()):
            counts[(row["method"], inspect(row))] += 1
    print(dict(counts))
