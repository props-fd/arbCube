"""Independently check table consistency, label splits, and sticker replay."""

from pathlib import Path
import argparse
import json
import numpy as np
from observations import HERE, TRANS, load, observe
from value_observations import state_observations, tables
from packing import masks
from cube import GOAL, apply, parse


def main(a):
    lib = load()
    tabs = tables()
    for data in tabs:
        assert np.all(data.min(1) == 0)
    exact = {}
    splits = {}
    for k in [
        "train",
        "additional",
        "value-extra",
        "validation",
        "extra",
        "official",
        "fresh",
    ]:
        name = "value-extra.npz" if k == "value-extra" else f"{k}-labels.npz"
        z = np.load((a.cache if k in ["value-extra", "fresh"] else a.labels) / name)
        s = z["s"]
        keys = set(map(bytes, np.ascontiguousarray(s, dtype=np.int32)))
        if len(keys) != len(s):
            raise AssertionError(f"Duplicate cube states in {k}")
        if any(keys & old for old in exact.values()):
            raise AssertionError(f"Overlapping {k} states")
        exact[k] = keys
        splits[k] = len(keys)
        h = state_observations(s[:1200], tabs)
        d = z["d"][: len(h)]
        assert (h[:, 27:].max(1) <= d).all()
    fresh = np.load(a.cache / "fresh-labels.npz")
    s = fresh["s"][:180]
    z = observe(lib, s)
    packed = masks(lib, s)
    real_bounds = state_observations(
        TRANS[np.arange(6), np.arange(18)[:, None], s[:, None, :]].reshape(-1, 6), tabs
    )[:, 27:].reshape(len(s), 18, 20)
    np.testing.assert_array_equal(
        z[:, :, 38:].reshape(len(s), 18, 20, 8)[:, :, :, 0], real_bounds
    )
    lut = np.array(
        [[(i // 3**j) % 3 - 1 for j in range(3)] for i in range(27)], np.int8
    )
    grand = real_bounds[:, :, :, None] + lut[packed].reshape(len(s), 18, 20, 15)
    first = TRANS[np.arange(6), np.arange(18)[:, None], s[:, None, :]]
    nextm = np.array(
        [
            [3 * ((m // 3 + o) % 6) + p for o in range(1, 6) for p in range(3)]
            for m in range(18)
        ]
    )
    after = TRANS[np.arange(6), nextm[:, :, None], first[:, :, None, :]]
    true = state_observations(after.reshape(-1, 6), tabs)[:, 27:].reshape(
        len(s), 18, 15, 20
    )
    np.testing.assert_array_equal(grand.transpose(0, 1, 3, 2), true)
    verification = {}
    gold = np.load(a.labels / "official-labels.npz")["d"]
    for f in a.out.glob("*full_plans.jsonl"):
        cnt = 0
        for i, line in enumerate(f.read_text().splitlines()):
            row = json.loads(line)
            scramble = parse(row["scramble"])
            for name, plan in row["methods"].items():
                steps = parse(plan["solution"])
                if len(steps) != plan["turns"] or not np.array_equal(
                    apply(GOAL, scramble + steps), GOAL
                ):
                    raise ValueError(name)
                assert len(parse(plan["prefix"])) == gold[i]
                cnt += 1
        assert i + 1 == 240
        verification[f.name] = cnt
    greedy = {}
    for f in a.out.glob("*greedy_full.jsonl"):
        pairs = 0
        for line in f.read_text().splitlines():
            row = json.loads(line)
            scramble = parse(row["scramble"])
            for plan in row["methods"].values():
                moves = parse(plan["solution"])
                assert len(moves) == plan["turns"]
                assert np.array_equal(apply(GOAL, scramble + moves), GOAL)
                pairs += 1
        greedy[f.name] = pairs
    q = dict(
        greedy_full_replays=greedy,
        split_counts=splits,
        disjoint=True,
        triple_table_bytes=tabs[2].nbytes,
        single_pair_triple_bytes=sum(x.nbytes for x in tabs),
        child_triples_checked=len(s) * 18 * 20,
        grandchild_triples_checked=len(s) * 18 * 15 * 20,
        full_replay=verification,
    )
    (a.out / "audit.json").write_text(json.dumps(q, indent=2) + "\n")
    print(q)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    main(p.parse_args())
