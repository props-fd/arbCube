"""Check first-move score tables, teacher labels and the complete archived face-turn sequences."""

from pathlib import Path
import argparse, csv, json
import numpy as np
from bank import HERE
from engine import replay_stickers
from cube import GOAL, apply, parse


def audit(out):
    records = [
        json.loads(row) for row in (out / "full_plans.jsonl").read_text().splitlines()
    ]
    assert len(records) == len({r["id"] for r in records}) == 240
    paths = 0
    for row in records:
        scramble = list(parse(row["scramble"]))
        for name, plan in row["methods"].items():
            prefix = list(parse(plan["opening"]))
            moves = list(parse(plan["full_solution"]))
            assert moves[: len(prefix)] == prefix and len(moves) == plan["turns"]
            assert replay_stickers(scramble + prefix)
            assert np.array_equal(apply(GOAL, scramble + moves), GOAL)
            paths += 1
    with (out / "per_start.csv").open() as f:
        rows = list(csv.DictReader(f))
    summary = json.loads((out / "summary.json").read_text())
    assert len(rows) == summary["n"] == 6492
    for method, data in summary["metrics"].items():
        assert sum(int(r[method]) for r in rows) == data["correct"]
    print(
        len(rows),
        "first-turn rows,",
        paths,
        "independently replayed archived solutions.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "results")
    audit(p.parse_args().out)
