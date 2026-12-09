"""Replay every complete recorded solution and validate held-out starts and train labels."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from transfer import HERE, MODES, SEEDS, digest_state, prepare_imports, read_jsonl


def verify(archive, study, out, cases):
    engine, color, decode, _, replay = prepare_imports(study)
    Cube = engine(archive)
    fresh = out / "replication_cases.jsonl"
    for d, replication in ((4, False), (5, False), (5, True)):
        active_modes = (
            (
                "source",
                "source_rewired",
                "random",
                "random_rewired",
                "source_cycled",
                "random_cycled",
            )
            if replication
            else (*MODES, "source_cycled", "random_cycled")
        )
        cube = Cube("3" * d)
        rows = [
            r
            for r in read_jsonl(fresh if replication else cases)
            if r["dimension"] == d
        ]
        expected = {}

        def parse(line, cube=cube):
            return [decode(t, cube) for t in line.split()]

        for r in rows:
            s = replay(cube, cube.solved, parse(r["scramble"]))
            assert color(s) == r["start"] and all(
                np.any((s != cube.solved) & (s // 2 == a)) for a in range(d)
            )
            expected[r["case"]] = s, r["scramble"]
        test_keys = {digest_state(s) for s, _ in expected.values()}
        assert len(test_keys) == 128
        if replication:
            omitted = {r["start"] for r in read_jsonl(cases) if r["dimension"] == d}
            assert omitted.isdisjoint(r["start"] for r in rows)
        count = 0
        for seed in SEEDS:
            train = read_jsonl(out / f"train_{d}d_seed{seed}.jsonl")
            train_keys = set()
            for r in train:
                path = parse(r["scramble"])
                s = replay(cube, cube.solved, path)
                key = digest_state(s)
                assert (
                    2 <= len(path) <= 8
                    and key == r["state_sha256"]
                    and key not in train_keys
                    and key not in test_keys
                )
                train_keys.add(key)
            assert len(train_keys) == 1024
            if replication:
                paths = read_jsonl(out / f"replication_paths_{d}d_seed{seed}.jsonl")
            else:
                paths = read_jsonl(out / f"paths_{d}d_seed{seed}.jsonl")
                paths += read_jsonl(out / f"relation_{d}d_seed{seed}.jsonl")
            seen = Counter()
            for r in paths:
                s, scramble = expected[r["case"]]
                assert (
                    r["scramble"] == scramble
                    and r["start"] == color(s)
                    and r["dimension"] == d
                    and r["seed"] == seed
                )
                seen[r["mode"], r["case"]] += 1
                if r["solution"] is not None:
                    path = parse(r["solution"])
                    assert len(path) <= 8 and cube.is_solved(replay(cube, s, path))
                    count += 1
            assert seen == Counter((m, k) for m in active_modes for k in expected)
        print(
            f"{d}D {'fresh' if replication else 'primary'}: {len(test_keys)} full-puzzle starts, {count} successful solutions replayed",
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--cases", type=Path, default=HERE.parent / "cases.jsonl")
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    verify(a.archive, a.study, a.out, a.cases)
