"""Disjoint whole-cube positions certified at exact distances four, five and six."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from oracle import Oracle

HERE = Path(__file__).resolve().parent


def make(repo):
    sys.path.insert(0, str(repo / "experiments/dimension_transfer/solutions"))
    from puzzle import load_engine, color_string, encode_move, replay, witnesses

    cube = load_engine(repo / "cubetransfer.zip")("3333")
    t = time.perf_counter()
    oracle = Oracle(cube)
    print("oracle", oracle.sizes(), round(time.perf_counter() - t, 2), flush=True)
    old = np.load(repo / "experiments/dimension_transfer/geometry/results/3333.npz")
    for d in (1, 2, 3, 4):
        for i in np.flatnonzero(old["depths"] == d)[:24]:
            depth, good = oracle.label(old["states"][i], d)
            assert d == depth and np.array_equal(good, old["good"][i])
    excluded = {s.tobytes() for s in old["states"]}
    states = []
    labels = []
    splits = []
    depths = []
    path = HERE / "results/cases.jsonl"
    with path.open("w") as out:
        for split, n in [("train", 384), ("validation", 128), ("test", 256)]:
            for d in (4, 5, 6):
                rng = np.random.default_rng(
                    [250981, d, {"train": 11, "validation": 29, "test": 47}[split]]
                )
                done = 0
                proposed = 0
                t = time.perf_counter()
                while done < n:
                    s, m = cube.walks(48, d, rng)
                    for state, word in zip(s[:, -1], m):
                        state = state.astype(np.uint8)
                        proposed += 1
                        key = state.tobytes()
                        if key in excluded or not all(witnesses(cube, state)):
                            continue
                        dep, good = oracle.label(state, d)
                        if dep != d:
                            continue
                        assert good[cube.inv[word[-1]]] and np.array_equal(
                            replay(cube, cube.solved, word), state
                        )
                        excluded.add(key)
                        done += 1
                        states.append(state)
                        labels.append(good)
                        depths.append(d)
                        splits.append(split)
                        print(
                            json.dumps(
                                dict(
                                    split=split,
                                    depth=d,
                                    case=done,
                                    scramble=" ".join(encode_move(cube.moves[a]) for a in word),
                                    start=color_string(state),
                                    optimal_first=[
                                        encode_move(cube.moves[a]) for a in np.flatnonzero(good)
                                    ],
                                ),
                                separators=(",", ":"),
                            ),
                            file=out,
                        )
                        if done == n:
                            break
                print(split, d, proposed, round(time.perf_counter() - t, 2), flush=True)
    np.savez_compressed(
        HERE / "results/cases.npz", states=states, good=labels, depth=depths, split=splits
    )
    (HERE / "results/oracle.json").write_text(json.dumps(oracle.sizes(), indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, default=HERE.parents[2])
    make(p.parse_args().repo.resolve())
