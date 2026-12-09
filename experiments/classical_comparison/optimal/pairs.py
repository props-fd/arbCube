"""Stress-test IDA* ordering against 276 exact, interacting, oriented cubie-pair PDBs."""

import argparse
from itertools import combinations
import json
from pathlib import Path
import hashlib
import sys
import time

import numpy as np
import torch
from run import bootstrap, shortest_verified
from solver import Guide, OrientedPieces, backward_table, solve

HERE = Path(__file__).resolve().parent


class JointPatterns:
    """Exact two-piece pattern distances for every pair of the 4D two-sticker pieces."""

    def __init__(self, pdb):
        pieces = pdb.edge_pieces
        poses = np.flatnonzero(np.isin(pdb.pose_slot, pieces))
        self.n = len(poses)
        self.local = np.full(len(pdb.pose_slot), -1)
        self.local[poses] = np.arange(len(poses))
        move = self.local[pdb.move[:, poses]]
        joint_move = (move[:, :, None] * self.n + move[:, None, :]).reshape(
            len(move), -1
        )
        self.i, self.j = np.array(list(combinations(pieces, 2))).T
        self.rows = np.arange(len(self.i))
        self.table = np.full((len(self.i), self.n**2), 127, dtype=np.int16)
        for r, (i, j) in enumerate(zip(self.i, self.j)):
            home = self.local[pdb.idle[i]] * self.n + self.local[pdb.idle[j]]
            row = self.table[r]
            row[home] = 0
            frontier = np.array([home])
            level = 0
            while frontier.size:
                level += 1
                neighbors = np.unique(joint_move[:, frontier])
                frontier = neighbors[row[neighbors] == 127]
                row[frontier] = level

    def distances(self, states):
        code = (
            self.local[states[..., self.i]] * self.n + self.local[states[..., self.j]]
        )
        result = self.table[self.rows, code]
        return result


def main(root):
    sys.path.insert(0, str(root / "experiments/dimension_transfer/solutions"))
    from puzzle import load_engine, sample, color_string, encode_move, replay

    torch.set_num_threads(1)
    cube = load_engine(root / "cubetransfer.zip")("3333")
    pdb = OrientedPieces(cube)
    t = time.perf_counter()
    joint = JointPatterns(pdb)
    pair_setup = time.perf_counter() - t
    perimeter = backward_table(cube, 3)
    guide = Guide(root, cube)
    used = set()
    for f in ("paths.jsonl", "confirmation_paths.jsonl"):
        for l in (HERE / "results" / f).read_text().splitlines():
            used.add(json.loads(l)["start"])
    used.update(
        json.loads(l)["start"]
        for l in (root / "experiments/graph_transfer/cases.jsonl")
        .read_text()
        .splitlines()
    )
    nread = root / "experiments/graph_transfer/encoder/results"
    train = {
        json.loads(l)["state_sha256"]
        for p in nread.glob("train_4d*.jsonl")
        for l in p.read_text().splitlines()
    }

    def cohort(seed, n):
        result = []
        for d in (6, 7):
            k = 0
            for s, gen in sample(cube, d, n + 32, seed):
                s = s.astype(np.uint8)
                if (
                    color_string(s) in used
                    or hashlib.sha256(s.tobytes()).hexdigest() in train
                ):
                    continue
                used.add(color_string(s))
                result.append((s, gen, d))
                k += 1
                if k == n:
                    break
            assert k == n
        return result

    val = cohort(146182, 16)
    tests = cohort(4258931, 128)
    validation = []

    def evaluate(config):
        outputs = [
            solve(cube, pdb, perimeter, guide, s, config, 8, 3, True, joint)
            for s, gen, d in val
        ]
        record = dict(
            config=config,
            expanded=sum(r["expanded"] for r in outputs),
            seconds=sum(r["seconds"] for r in outputs),
        )
        validation.append(record)
        print(record, flush=True)
        return record

    def choose(configs):
        return min(map(evaluate, configs), key=lambda r: (r["expanded"], r["seconds"]))[
            "config"
        ]

    plain = choose(
        (m, 0, "all") for m in ("square", "pair_sum", "pair_square", "pair_both")
    )
    learned = choose(
        (plain[0], w, level) for level in ("all", "root") for w in (0.25, 0.5, 0.75)
    )
    (HERE / "results/pair_selection.json").write_text(
        json.dumps(validation, indent=2) + "\n"
    )
    rows = []
    with (HERE / "results/pair_paths.jsonl").open("w") as out:
        for case, (s, gen, d) in enumerate(tests):
            row = dict(
                case=case + 1,
                walk_length=d,
                start=color_string(s),
                scramble=" ".join(encode_move(cube.moves[a]) for a in gen),
            )
            order = [("classical", plain), ("graph", learned)]
            if case % 2:
                order.reverse()
            for label, cfg in order:
                v = solve(cube, pdb, perimeter, guide, s, cfg, 8, 3, True, joint)
                ids = v.pop("ids")
                assert cube.is_solved(replay(cube, s, ids))
                row[label] = dict(
                    **v,
                    length=len(ids),
                    solution=" ".join(encode_move(cube.moves[a]) for a in ids),
                )
            length = row["classical"]["length"]
            assert length == row["graph"]["length"] and shortest_verified(
                cube, perimeter, s, length
            )
            print(json.dumps(row), file=out, flush=True)
            rows.append(row)
            if (case + 1) % 64 == 0:
                print("eval", case + 1, flush=True)
    info = dict(
        n=len(rows),
        classical=plain,
        graph=learned,
        pair_count=len(joint.table),
        pair_entries=int(joint.table.size),
        reachable_pairs=int((joint.table != 127).sum()),
        setup_seconds=pair_setup,
        overall=bootstrap(rows, np.random.default_rng(72153)),
        by_walk={
            d: bootstrap(
                [r for r in rows if r["walk_length"] == d],
                np.random.default_rng(735893 + d),
            )
            for d in (6, 7)
        },
    )
    (HERE / "results/pair_summary.json").write_text(json.dumps(info, indent=2) + "\n")
    print(info, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    main(p.parse_args().root.resolve())
