"""Evaluate the locked orderings on fresh starts against a stronger symbolic solver."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from run import bootstrap, shortest_verified
from solver import Guide, OrientedPieces, backward_table, solve

HERE = Path(__file__).resolve().parent


def run(root):
    sys.path.insert(0, str(root / "experiments/dimension_transfer/solutions"))
    from puzzle import color_string, encode_move, load_engine, replay, sample

    torch.set_num_threads(1)
    cube = load_engine(root / "cubetransfer.zip")("3333")
    pdb = OrientedPieces(cube)
    guide = Guide(root, cube)
    edge = pdb.edge_pieces
    for permutation in cube.slot_perm:
        assert set(permutation[edge]) == set(edge)
        assert (
            np.triu(permutation[edge, None] > permutation[None, edge], 1).sum() % 2
        ) == 1
    setups = {}
    tables = {}
    for radius in (2, 3):
        t = time.perf_counter()
        tables[radius] = backward_table(cube, radius)
        setups[radius] = time.perf_counter() - t
    summary = json.loads((HERE / "results/summary.json").read_text())
    configs = {k: summary[k] for k in ("classical", "graph")}
    previous = {
        json.loads(s)["start"]
        for s in (HERE / "results/paths.jsonl").read_text().splitlines()
    }
    previous.update(
        json.loads(s)["start"]
        for s in (root / "experiments/graph_transfer/cases.jsonl")
        .read_text()
        .splitlines()
    )
    for d in (6, 7):
        for s, _ in sample(cube, d, 16, 146182):
            previous.add(color_string(s))
    training = {
        json.loads(l)["state_sha256"]
        for p in (root / "experiments/graph_transfer/encoder/results").glob(
            "train_4d_seed*.jsonl"
        )
        for l in p.read_text().splitlines()
    }

    def hash_state(s):
        return hashlib.sha256(s.astype(np.uint8).tobytes()).hexdigest()

    alphabet = "aAbBcCdD"
    for s in previous:
        if len(s) == 216:
            assert hash_state(np.array([alphabet.index(c) for c in s])) not in training
    rows_by = defaultdict(list)
    with (HERE / "results/confirmation_paths.jsonl").open("w") as out:
        for length in (6, 7):
            n = 0
            for s, gen in sample(cube, length, 160, 18713695):
                s = s.astype(np.uint8)
                text = color_string(s)
                if text in previous or hash_state(s) in training:
                    continue
                n += 1
                previous.add(text)
                row = dict(
                    case=n + (128 if length == 7 else 0),
                    walk_length=length,
                    start=text,
                    scramble=" ".join(encode_move(cube.moves[a]) for a in gen),
                )
                modes = [
                    (label, radius)
                    for radius in (2, 3)
                    for label in ("classical", "graph")
                ]
                shift = n % len(modes)
                for label, radius in modes[shift:] + modes[:shift]:
                    v = solve(
                        cube,
                        pdb,
                        tables[radius],
                        guide,
                        s,
                        configs[label],
                        8,
                        radius,
                        radius == 3,
                    )
                    ids = v.pop("ids")
                    assert cube.is_solved(replay(cube, s, ids))
                    row[f"{label}_{radius}"] = dict(
                        **v,
                        length=len(ids),
                        solution=" ".join(encode_move(cube.moves[a]) for a in ids),
                    )
                lengths = {row[f"{label}_{r}"]["length"] for label, r in modes}
                assert len(lengths) == 1 and shortest_verified(
                    cube, tables[3], s, lengths.pop()
                )
                print(json.dumps(row), file=out, flush=True)
                for radius in (2, 3):
                    rows_by[radius].append(
                        dict(
                            walk_length=length,
                            **{m: row[f"{m}_{radius}"] for m in configs},
                        )
                    )
                if n == 128:
                    break
            print("finished", length, n, flush=True)
            assert n == 128
    result = dict(
        perimeter_setup_seconds=setups,
        perimeter_sizes={r: len(t) for r, t in tables.items()},
        by_radius={
            r: dict(
                overall=bootstrap(rows, np.random.default_rng(894126)),
                by_walk={
                    d: bootstrap(
                        [v for v in rows if v["walk_length"] == d],
                        np.random.default_rng(84126 + d),
                    )
                    for d in (6, 7)
                },
            )
            for r, rows in rows_by.items()
        },
    )
    (HERE / "results/confirmation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    run(p.parse_args().root.resolve())
