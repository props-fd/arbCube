"""Check all published scrambles, solutions, axis witnesses and exact distances."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

from subspace import ARCHIVE_SHA, DistanceCertificate, digest, name, replay, witnesses


def verify(archive, cases):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Wrong cubetransfer archive")
    sys.path.insert(0, str(archive.resolve() / "cubetransfer"))
    from cube import Cube

    cube = Cube("3333")
    cert = DistanceCertificate(cube)
    labels = [name(m) for m in cube.moves]
    n_starts, n_trials, n_solved = 0, 0, 0
    for line in cases.read_text().splitlines():
        r = json.loads(line)
        scramble = r["scramble_ids"]
        assert r["scramble"] == [labels[i] for i in scramble]
        state = replay(cube, cube.solved, scramble)
        assert digest(state) == r["endpoint_sha256"]
        assert cert.exact(state, len(scramble)) == r["exact_qtm"]
        indices = witnesses(cube, state)
        assert indices == [None if w is None else w["slot"] for w in r["axis_witnesses"]]
        if r["stratum"] == "coupled":
            assert None not in indices
        else:
            assert all(3 not in (cube.moves[i]["axis"], *cube.moves[i]["plane"][:2]) for i in scramble)
        for sol in r["solutions"].values():
            n_trials += 1
            if sol is None:
                continue
            assert sol["moves"] == [labels[i] for i in sol["ids"]]
            assert cube.is_solved(replay(cube, state, sol["ids"]))
            n_solved += 1
        n_starts += 1
    print(
        f"Verified {n_starts} exact-distance starts and {n_solved} complete solutions from {n_trials} trials."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--cases", type=Path, default=Path(__file__).resolve().parent / "results/cases.jsonl")
    args = p.parse_args()
    verify(args.archive, args.cases)
