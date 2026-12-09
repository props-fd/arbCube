"""Independently replay all graph-control sequences and confirm the matched source retraining."""

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def verify(study, archive):
    sys.path.insert(0, str(study.resolve() / "solutions"))
    from puzzle import color_string, decode_move, load_engine, replay

    Cube = load_engine(archive)
    cubes = {d: Cube("3" * d) for d in (3, 4, 5)}
    counts = Counter()
    for path in sorted((HERE / "results").glob("*d_*.jsonl")):
        rows = [json.loads(s) for s in path.read_text().splitlines()]
        assert len(rows) == 128 and len({r["case"] for r in rows}) == 128
        for r in rows:
            d = r["dimension"]
            cube = cubes[d]
            scramble = [decode_move(t, cube) for t in r["scramble"].split()]
            start = replay(cube, cube.solved, scramble)
            assert color_string(start) == r["start"]
            counts["attempts"] += 1
            if r["solution"] is not None:
                solution = [decode_move(t, cube) for t in r["solution"].split()]
                assert (
                    len(solution) == r["length"] <= 8 and r["table_suffix_turns"] == 0
                )
                assert cube.is_solved(replay(cube, start, solution))
                counts["full_solutions"] += 1
                counts[f"{d}d_full_solutions"] += 1
    assert counts["attempts"] == 128 * 3 * 3 * 2
    saved = torch.load(HERE / "results/grid_0.pt", weights_only=True)
    supplied = torch.load(study / "patches/results/source_0.pt", weights_only=True)
    assert saved.keys() == supplied.keys() and all(
        torch.equal(saved[k], v) for k, v in supplied.items()
    )
    counts["identical_grid_checkpoint_tensors"] = len(saved)
    for metadata in (HERE / "results").glob("*_[0-2].json"):
        r = json.loads(metadata.read_text())
        assert (
            r["checkpoint_sha256"]
            == hashlib.sha256(metadata.with_suffix(".pt").read_bytes()).hexdigest()
        )
    (HERE / "results/replay.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(json.dumps(counts))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--prior-study", type=Path, required=True)
    ap.add_argument("--archive", type=Path, required=True)
    args = ap.parse_args()
    verify(args.prior_study, args.archive)
