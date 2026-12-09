"""Fixed, shared target endpoints. Generate independently from model training or predictions."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_STUDY = HERE.parent / "dimension_transfer"


def make(study, seed=67241039):
    sys.path.insert(0, str(study / "solutions"))
    from puzzle import color_string, encode_move, load_engine, replay, sample, witnesses

    Cube = load_engine(study.parents[1] / "cubetransfer.zip")
    old = set()
    for source in [
        study / "patches/results/patch_paths.jsonl",
        study / "patches/results/confirmation_paths.jsonl",
    ]:
        old.update(json.loads(line)["start"] for line in source.read_text().splitlines())
    old_hash = set()
    for source, key in [
        (study / "subspace/results/cases.jsonl", "endpoint_sha256"),
        (study.parent / "transfer_audit/results/narrow/cases.jsonl", "start_sha256"),
    ]:
        old_hash.update(json.loads(line)[key] for line in source.read_text().splitlines())
    four = Cube("3333")
    for source in (study / "adaptation/results").glob("*.jsonl"):
        if not (source.stem.startswith("train_") or source.stem == "test"):
            continue
        for line in source.read_text().splitlines():
            row = json.loads(line)
            old.add(color_string(replay(four, four.solved, row["scramble"])))
    with (HERE / "cases.jsonl").open("w") as out:
        for dim in (4, 5):
            cube = Cube("3" * dim)
            count = 0
            for state, ids in sample(cube, 6, 512, seed):
                start = color_string(state)
                if (
                    start in old
                    or hashlib.sha256(state.astype("uint8").tobytes()).hexdigest() in old_hash
                ):
                    continue
                assert (
                    all(witnesses(cube, state)) and (replay(cube, cube.solved, ids) == state).all()
                )
                count += 1
                print(
                    json.dumps(
                        dict(
                            dimension=dim,
                            case=count,
                            start=start,
                            scramble=" ".join(encode_move(cube.moves[i]) for i in ids),
                            walk_length=6,
                        )
                    ),
                    file=out,
                )
                old.add(start)
                if count == 128:
                    break
            assert count == 128


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    make(p.parse_args().study.resolve())
