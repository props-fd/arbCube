"""Replay each exported optimal word from stickers and independently certify distance."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
from run import shortest_verified
from solver import backward_table

HERE = Path(__file__).resolve().parent


def verify(root):
    sys.path.insert(0, str(root / "experiments/dimension_transfer/solutions"))
    from puzzle import color_string, decode_move, load_engine, replay, witnesses

    cube = load_engine(root / "cubetransfer.zip")("3333")
    goal = cube.solved.astype(np.uint8)
    table = backward_table(cube, 3)
    moves = {}

    def decode(txt):
        ids = []
        for s in txt.split():
            if s not in moves:
                moves[s] = decode_move(s, cube)
            ids.append(moves[s])
        return ids

    summary = {}
    seen = {}
    sources = sorted((HERE / "results").glob("*paths.jsonl")) + [
        HERE / "results/hand_audit.jsonl"
    ]
    for file in sources:
        num = proofs = 0
        for line in file.read_text().splitlines():
            row = json.loads(line)
            state = replay(cube, goal, decode(row["scramble"]))
            assert color_string(state) == row["start"] and all(witnesses(cube, state))
            lengths = set()
            for key, v in row.items():
                if isinstance(v, dict) and "solution" in v:
                    ids = decode(v["solution"])
                    assert v["length"] == len(ids) and cube.is_solved(
                        replay(cube, state, ids)
                    )
                    lengths.add(len(ids))
                    num += 1
            assert len(lengths) == 1
            length = lengths.pop()
            if file.name == "hand_audit.jsonl":
                assert seen[row["start"]] == ("compact_paths.jsonl", length)
            else:
                assert row["start"] not in seen and shortest_verified(
                    cube, table, state, length
                )
                seen[row["start"]] = (file.name, length)
            proofs += 1
        summary[file.name] = dict(
            starts=proofs,
            shortest_full_paths=num,
            unique_to_study=(0 if file.name == "hand_audit.jsonl" else proofs),
        )
    (HERE / "results/verification.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    verify(p.parse_args().root.resolve())
