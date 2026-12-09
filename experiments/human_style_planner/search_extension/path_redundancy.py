"""Audit local simplification and repeated physical states on complete returned paths."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "assessment"))
from trajectory import BOARD, rollout


def collapse(turns):
    """Exactly merge consecutive turns of the same physical face into a single HTM."""
    stack = []
    for move in turns:
        if stack and stack[-1] // 3 == move // 3:
            power = (stack.pop() % 3 + 2 + move % 3) % 4
            if power:
                stack.append(3 * (move // 3) + power - 1)
        else:
            stack.append(move)
    return stack


def diagnose(scramble, moves):
    """Loop erase repeated physical states on the adjacent-merged fixed-frame trajectory."""
    merged = collapse(moves)
    trace = rollout(scramble, merged)
    if not np.array_equal(trace[-1], BOARD.goal_color):
        raise ValueError("Diagnostics need a complete path.")
    first = trace[0].tobytes()
    stack = [first]
    index = {first: 0}
    for state in trace[1:]:
        key = state.tobytes()
        if key in index:
            keep = index[key] + 1
            for obsolete in stack[keep:]:
                del index[obsolete]
            del stack[keep:]
        else:
            index[key] = len(stack)
            stack.append(key)
    loops = len(merged) - (len(stack) - 1)
    return dict(turns=len(moves), adjacent_saved=len(moves)-len(merged),
                merged_turns=len(merged), loop_saved=loops, contains_loop=int(loops > 0))


def summarize(rows):
    return {"n": len(rows), **{
        key: float(np.mean([v[key] for v in rows.values()]))
        for key in next(iter(rows.values()))}}


def evaluate(paths):
    methods = defaultdict(dict)
    for path in paths:
        with path.open() as f:
            for line in f:
                row = json.loads(line)
                if "human" in row:
                    method, moves = "recorded_human_40", row["human"]
                else:
                    method, moves = row["method"], row["moves"]
                if row["id"] in methods[method]:
                    raise ValueError(("duplicate", method, row["id"]))
                methods[method][row["id"]] = diagnose(row["scramble_moves"], moves)
    report = {"metrics": {k: summarize(v) for k, v in methods.items()}}
    pair = {}
    rng = np.random.default_rng(5430120)
    for left, right in (("mean_graph", "graph"), ("mean_tree", "boosted"), ("mean_graph", "mean_tree")):
        if left not in methods or right not in methods:
            continue
        if methods[left].keys() != methods[right].keys():
            raise ValueError(("unpaired", left, right))
        ordered = sorted(methods[left])
        samples = rng.integers(0, len(ordered), (4000,len(ordered)))
        pair[left + " minus " + right] = {}
        for key in ("turns", "adjacent_saved", "merged_turns", "loop_saved", "contains_loop"):
            diff = np.array([methods[left][k][key]-methods[right][k][key] for k in ordered])
            bounds = np.quantile(diff[samples].mean(axis=1), [0.025, 0.975])
            pair[left + " minus " + right][key] = [float(diff.mean()), *map(float,bounds)]
    report["paired_mean_and_95_interval"] = pair
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.write_text(json.dumps(evaluate(args.paths), indent=2) + "\n")
