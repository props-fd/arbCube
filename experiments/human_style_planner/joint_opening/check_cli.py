"""Verify the top three live solutions against saved turns and instruction text."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

from joint import HERE, ROOT, display, load_rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    cases = load_rows(ROOT / "human_agreement/starts.jsonl")
    plans = load_rows(a.out / "panel_plans.jsonl")
    checked = []
    for row in cases[::7]:
        expected = [r for r in plans if r["method"] == "graph" and r["id"] == row["id"]]
        if not expected:
            continue
        start = perf_counter()
        cmd = [
            sys.executable,
            "-B",
            str(HERE / "joint.py"),
            "--out",
            str(a.out),
            "--solve",
            display(row["scramble_moves"]),
            "--json",
        ]
        actual = json.loads(subprocess.check_output(cmd))
        seconds = perf_counter() - start
        assert len(expected) == len(actual) == 3
        for ref, candidate in zip(expected, actual):
            assert all(
                ref[k] == candidate[k]
                for k in ("opening", "cross", "instructions", "moves", "verified")
            )
        checked.append(dict(id=row["id"], seconds=seconds, verified_plans=len(actual)))
    for scramble in ("", "R R'"):
        result = subprocess.check_output(
            [
                sys.executable,
                "-B",
                str(HERE / "joint.py"),
                "--out",
                str(a.out),
                "--solve",
                scramble,
                "--json",
            ]
        )
        assert json.loads(result) == []
    (a.out / "cli_check.json").write_text(
        json.dumps({"cases": checked, "solved_input_checks": 2}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
