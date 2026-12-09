"""Independently replay all returned long paths and their individual selected rewrites."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np

from refine import BLOCK, HERE, color_string, encode_move, load_engine, replay


def check(archive, records):
    Cube = load_engine(archive)
    engines = {d: Cube("3" * d) for d in (4, 5)}
    names = {d: {encode_move(m): i for i, m in enumerate(c.moves)} for d, c in engines.items()}
    count = solutions = replacements = 0
    with gzip.open(records, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            dim = row["dimension"]
            cube = engines[dim]

            def decode(s):
                return [names[dim][word] for word in s.split()]

            start = replay(cube, cube.solved, decode(row["scramble"]))
            assert color_string(start) == row["start"]
            original, simple = map(decode, (row["original"], row["simplified"]))
            ids = np.arange(len(cube.pos), dtype=np.uint16)
            effect = replay(cube, ids, original)
            assert cube.is_solved(replay(cube, start, original))
            assert np.array_equal(effect, replay(cube, ids, simple))
            for name, m in row["methods"].items():
                path = decode(m["solution"])
                assert len(path) == m["length"] and cube.is_solved(replay(cube, start, path))
                assert np.array_equal(effect, replay(cube, ids, path))
                recovered = []
                cursor = 0
                for window in row["windows"]:
                    offset = window["offset"]
                    assert offset >= cursor
                    baseline = simple[offset : offset + BLOCK]
                    edited = decode(window["selected"][name]["word"])
                    assert baseline == decode(window["original"])
                    assert np.array_equal(replay(cube, ids, baseline), replay(cube, ids, edited))
                    recovered += simple[cursor:offset] + edited
                    cursor = offset + BLOCK
                    replacements += len(edited) < BLOCK
                recovered += simple[cursor:]
                assert recovered == path
                solutions += 1
            count += 1
    print(
        f"Replayed {count} original and {solutions} postprocessed full paths; {replacements} accepted shortened method-window combinations."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--records", type=Path, default=HERE / "results/paths.jsonl.gz")
    args = p.parse_args()
    check(args.archive, args.records)
