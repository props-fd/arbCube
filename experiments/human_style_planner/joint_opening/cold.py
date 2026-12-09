"""Time a fresh process producing three complete plans on 12 evenly spaced competition starts."""

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from joint import HERE, ROOT, display, load_rows
from opening_experiment.opening import BOARD, canonical, inspect, rollout


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "results")
    args = p.parse_args()
    manifest = load_rows(ROOT / "data/wca_benchmark.jsonl")
    assert len(manifest) == 240
    runs = []
    for row in manifest[::20]:
        scramble = row["scramble_moves"]
        command = [
            sys.executable,
            "-B",
            str(HERE / "joint.py"),
            "--out",
            str(args.out),
            "--solve",
            display(scramble),
            "--method",
            "graph",
            "--k",
            "3",
            "--json",
        ]
        start = time.perf_counter()
        raw = subprocess.check_output(command)
        elapsed = time.perf_counter() - start
        plans = json.loads(raw)
        assert len(plans) == 3 and len({(p["opening"], p["cross"]) for p in plans}) == 3
        for plan in plans:
            assert plan["scramble_moves"] == scramble and inspect(plan)
            assert np.array_equal(
                rollout(scramble, plan["moves"])[-1], BOARD.goal_color
            )
            assert canonical(plan["moves"])[0] == plan["opening"]
        runs.append(
            {
                "id": row["id"],
                "scramble_moves": scramble,
                "cold_seconds": elapsed,
                "turns": [len(plan["moves"]) for plan in plans],
                "instructions": [len(plan["instructions"]) for plan in plans],
            }
        )
        print(row["id"], round(elapsed, 3), flush=True)
    times = np.array([r["cold_seconds"] for r in runs])
    out = {
        "selection": "Every twentieth published WCA benchmark start, beginning with row zero.",
        "scope": "From fresh process launch through serialization and exit. CLI independently replays all paths; the caller also replays every selected output.",
        "machine": platform.machine(),
        "system": platform.platform(),
        "cases": len(runs),
        "fully_verified_plans": 3 * len(runs),
        "median": float(np.median(times)),
        "p95": float(np.quantile(times, 0.95)),
        "max": float(times.max()),
        "under2": int((times < 2).sum()),
        "under15": int((times < 15).sum()),
        "max_instructions": max(max(r["instructions"]) for r in runs),
        "runs": runs,
    }
    (args.out / "cold.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
