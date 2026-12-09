"""Serial CPU latency from scramble notation to verified, named full-solution stages."""

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter


METHODS = ("graph", "classical", "linear_classical", "full_data_classical")


class TimedStages:
    """Time the original planner loop, including its stage-specific oracle requests."""

    def __init__(self, stages):
        self.stages = stages
        self.times = Counter()

    def __iter__(self):
        for kind in self.stages:
            start = perf_counter()
            yield kind
            self.times[kind] += 1000 * (perf_counter() - start)


def roots(path):
    sys.path.insert(0, str(path))
    import search_witness as pipeline
    import planner
    import numpy as np
    import torch

    torch.set_num_threads(1)
    return pipeline, planner, np, torch


def warm_one(pipeline, planner, bank, oracle, ranker, scramble):
    stages = TimedStages(planner.STAGES)
    planner.STAGES = stages
    try:
        start = perf_counter()
        seq = list(pipeline.parse(scramble))
        state = pipeline.from_moves(seq)
        parsed = perf_counter()
        opening, expansions = pipeline.solve(bank, state, ranker, 1024)
        if opening is None:
            raise RuntimeError("Opening search failed")
        opened = perf_counter()
        result = pipeline.complete(seq, opening, oracle)
        end = perf_counter()
    finally:
        planner.STAGES = stages.stages
    times = dict(
        total_ms=1000 * (end - start),
        parse_state_ms=1000 * (parsed - start),
        opening_ms=1000 * (opened - parsed),
        completion_ms=1000 * (end - opened),
    )
    times.update({f"{k}_ms": v for k, v in stages.times.items()})
    times["other_completion_ms"] = times["completion_ms"] - sum(stages.times.values())
    return result, dict(**times, expanded=expansions)


def quantiles(values, np):
    values = np.asarray(values)
    return dict(
        mean=float(values.mean()),
        median=float(np.median(values)),
        p95=float(np.quantile(values, 0.95)),
        maximum=float(values.max()),
    )


def main(args):
    path = args.source.resolve()
    pipe, planner, np, torch = roots(path)
    rows = [
        json.loads(line)
        for line in (path.parent / "data/wca_benchmark.jsonl").read_text().splitlines()
    ]
    bank = pipe.open_bank(args.cache)
    rankers = pipe.calibrate(path / "results")
    distances = np.load(args.cache / "official-labels.npz")["d"]
    stages = list(planner.STAGES)
    warm, cold = [], []
    oracle = pipe.Oracle()
    try:
        # Equal warm-up on one non-panel practice scramble before timing.
        practice = "U2 L2 F D2 B R2 U F' L2 D B' U2 L"
        for method in METHODS:
            warm_one(pipe, planner, bank, oracle, rankers[method], practice)
        for i, row in enumerate(rows):
            for method in METHODS[i % len(METHODS) :] + METHODS[: i % len(METHODS)]:
                solved, timing = warm_one(
                    pipe, planner, bank, oracle, rankers[method], row["scramble"]
                )
                instructions = solved["instructions"]
                assert (
                    solved["verified"]
                    and len(solved["opening"].split()) == distances[i]
                )
                assert solved["turns"] == sum(
                    len(step["moves"]) for step in instructions
                )
                warm.append(
                    dict(
                        id=row["id"],
                        method=method,
                        **timing,
                        verified=True,
                        turns=solved["turns"],
                        stages=len(instructions),
                        stage_names=[step["name"] for step in instructions],
                        stage_turns=[len(step["moves"]) for step in instructions],
                        solution=solved["full_solution"],
                    )
                )
    finally:
        oracle.close()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "latency_warm.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in warm)
    )
    known = {(r["id"], r["method"]): r for r in warm}
    for j, i in enumerate(np.linspace(0, len(rows) - 1, args.fresh, dtype=int)):
        row = rows[i]
        for method in METHODS[j % len(METHODS) :] + METHODS[: j % len(METHODS)]:
            cmd = [
                sys.executable,
                "-B",
                str(path / "search_witness.py"),
                "--cache",
                str(args.cache),
                "--method",
                method,
                "--solve",
                row["scramble"],
            ]
            start = perf_counter()
            p = subprocess.run(cmd, capture_output=True, text=True, check=True)
            duration = perf_counter() - start
            solved = json.loads(p.stdout)
            assert (
                solved["verified"]
                and solved["full_solution"] == known[row["id"], method]["solution"]
            )
            cold.append(
                dict(
                    id=row["id"],
                    method=method,
                    process_wall_ms=1000 * duration,
                    turns=solved["turns"],
                    stages=len(solved["instructions"]),
                    verified=True,
                )
            )
    if cold:
        with (args.out / "latency_fresh.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(cold[0]))
            writer.writeheader()
            writer.writerows(cold)
    hardware = platform.machine()
    if platform.system() == "Darwin":
        lines = subprocess.run(
            ["system_profiler", "SPHardwareDataType"], capture_output=True, text=True
        ).stdout
        hardware = {
            k: v.strip()
            for s in lines.splitlines()
            if ":" in s
            for k, v in [s.strip().split(":", 1)]
            if k in ("Model Name", "Chip", "Total Number of Cores", "Memory")
        }
    summary = dict(
        hardware=hardware,
        host_os=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        node=subprocess.check_output(["node", "--version"], text=True).strip(),
        torch_threads=torch.get_num_threads(),
        environment={
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS",
            )
        },
        runner="Sequential CPU solves; each of four methods warmed once. Method order rotates by scramble.",
        warm_scope="Parse scramble, project pieces, search, complete, verify, produce named instructions. Excludes warm-up, file reading, formatting/printing.",
        fresh_scope="Unmodified CLI in fresh Python and Node processes, cached five-piece table, normal OS file cache. Includes process launch, imports, all model loading, parse, solve, verification, JSON output and exit. No build cost.",
        stage_timing="Stage-loop wall times include skipped loops. other_completion_ms covers remaining completion, initial board, replay, validation and assembly.",
        warm_starts=len(rows),
        fresh_starts=args.fresh,
        stages=stages,
        methods={},
    )
    for method in METHODS:
        selected = [r for r in warm if r["method"] == method]
        times = {
            k: quantiles([r[k] for r in selected], np)
            for k in selected[0]
            if k.endswith("_ms")
        }
        counts = Counter(r["stages"] for r in selected)
        fresh_times = [r["process_wall_ms"] for r in cold if r["method"] == method]
        summary["methods"][method] = dict(
            warm_ms=times,
            fresh_process_ms=quantiles(fresh_times, np) if fresh_times else None,
            stage_count_distribution=counts,
            mean_turns=float(np.mean([r["turns"] for r in selected])),
            verified=sum(r["verified"] for r in selected),
        )
    (args.out / "latency_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path(__file__).resolve().parent)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--fresh", type=int, default=8)
    main(p.parse_args())
