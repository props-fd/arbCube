"""Replay each recorded 4D scramble and complete returned solution from scratch."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    parser.add_argument("--prior-cases", type=Path)
    args = parser.parse_args()
    repo = next((p for p in HERE.parents if (p / "cubetransfer.zip").is_file()), None)
    archive = args.archive or (repo / "cubetransfer.zip" if repo else None)
    prior = args.prior_cases or (repo / "experiments/transfer_audit/results/narrow/cases.jsonl" if repo else None)
    if archive is None or prior is None:
        parser.error("Provide --archive and --prior-cases outside a checkout")
    meta = json.loads((args.results / "metadata.json").read_text())
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == meta["archive_sha256"]
    assert hashlib.sha256(prior.read_bytes()).hexdigest() == meta["prior_cases_sha256"]
    sys.path.insert(0, str(archive.resolve() / "cubetransfer"))
    from cube import Cube
    cube = Cube("3333", metric="qtm")
    prior_keys = {r["start_sha256"] for r in map(json.loads, prior.read_text().splitlines()) if r["puzzle"] == "3333"}
    def replay(path, state):
        for move in path:
            if not 0 <= move < cube.M:
                raise ValueError("Unknown move")
            state = state[cube.gather[move]]
        return state
    def verify_starts(path, count, excluded):
        records = list(map(json.loads, path.read_text().splitlines()))
        assert len(records) == count
        indices = set()
        for i, row in enumerate(records):
            state = replay(row["scramble"], cube.solved)
            digest = hashlib.sha256(state.astype("uint8").tobytes()).hexdigest()
            assert i == row["case"] and len(row["scramble"]) == row["depth"]
            assert digest == row["state_sha256"] and digest not in indices and digest not in excluded
            assert row["inverse_move"] == cube.inv[row["scramble"][-1]] and not cube.is_solved(state)
            indices.add(digest)
        return records, indices
    test, test_keys = verify_starts(args.results / "test.jsonl", 448, prior_keys)
    for seed in meta["model_seeds"]:
        verify_starts(args.results / f"train_{seed}.jsonl", 2048, prior_keys | test_keys)
    verified = total = 0
    evaluations = set()
    search_ids = {r["case"] for r in test if r["depth"] == 6}
    for row in map(json.loads, (args.results / "paths_ranks.jsonl").read_text().splitlines()):
        key = (row["seed"], row["regime"], row["training_states"])
        assert key not in evaluations
        evaluations.add(key)
        assert len(row["paths"]) == 64 and {p["case"] for p in row["paths"]} == search_ids
        assert len(row["above"]) == len(row["tied"]) == 448
        assert all(0 <= a < 48 and 1 <= t <= 48 - a for a, t in zip(row["above"], row["tied"]))
        for p in row["paths"]:
            assert test[p["case"]]["scramble"] == p["scramble"]
            if p["solution"] is not None:
                assert len(p["solution"]) <= 8 and cube.is_solved(replay(p["scramble"] + p["solution"], cube.solved))
                verified += 1
            total += 1
    assert len(evaluations) == 54
    print(f"Verified {verified} solved paths among {total} attempts in {len(evaluations)} evaluations.")
    print("Verified all 448 test and 6,144 training records and train/test exclusions.")


if __name__ == "__main__":
    main()
