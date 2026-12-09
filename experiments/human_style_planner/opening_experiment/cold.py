"""Measure fresh-process opening planner latency and check each returned instruction."""

import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path(__file__).resolve().parent.parent
    )
    parser.add_argument(
        "--cli", type=Path, help="Optional path to the physical opening planner"
    )
    parser.add_argument(
        "--output", type=Path, default=Path(__file__).resolve().parent / "cold.json"
    )
    parser.add_argument("--n", type=int, default=12)
    args = parser.parse_args()
    root = args.root.resolve()
    cli = args.cli or root / "opening_experiment/opening.py"
    env = dict(
        os.environ,
        OPENBLAS_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    sys.path[:0] = [str(root / "assessment"), str(root / "solver")]
    from analyze import display_moves
    from human_judge import canonical
    from trajectory import BOARD, rollout
    from verify_outputs import inspect

    source = list(
        map(json.loads, (root / "data/wca_benchmark.jsonl").read_text().splitlines())
    )
    if not 1 <= args.n <= len(source):
        parser.error("--n must be in the range of the benchmark manifest")
    times = []
    for index in np.linspace(0, len(source) - 1, args.n, dtype=int):
        item = source[index]
        command = [
            sys.executable,
            str(cli),
            "--root",
            str(root),
            "--solve",
            item["scramble"],
            "--json",
        ]
        start = time.perf_counter()
        proc = subprocess.run(
            command, capture_output=True, text=True, check=True, env=env
        )
        duration = time.perf_counter() - start
        plan = json.loads(proc.stdout)
        assert plan["scramble_moves"] == item["scramble_moves"]
        assert inspect(plan)
        assert canonical(display_moves(plan["instructions"])) == canonical(
            plan["moves"]
        )
        assert np.array_equal(
            rollout(item["scramble_moves"], plan["moves"])[-1], BOARD.goal_color
        )
        times.append(
            dict(
                index=int(index),
                id=item["id"],
                wall_seconds=duration,
                turns=len(plan["moves"]),
                instructions=len(plan["instructions"]),
                verified=True,
            )
        )
        print(item["id"], f"{duration:.3f}s", flush=True)
    secs = [r["wall_seconds"] for r in times]
    summary = dict(
        method="physical_graph",
        benchmark_size=len(source),
        n=len(times),
        protocol="Sequential fresh Python and Node processes, including imports, model load, cross-table construction, solution search, internal verification, JSON serialization and process exit. Independent output checks run after timing. Operating system file caches are not flushed.",
        system=platform.system(),
        system_release=platform.release(),
        machine=platform.machine(),
        python=platform.python_version(),
        median=float(np.median(secs)),
        p95=float(np.quantile(secs, 0.95)),
        maximum=max(secs),
        under2=sum(t < 2 for t in secs),
        under15=sum(t < 15 for t in secs),
        max_instructions=max(r["instructions"] for r in times),
        runs=times,
    )
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print({k: v for k, v in summary.items() if k not in ("runs", "protocol")})


if __name__ == "__main__":
    main()
