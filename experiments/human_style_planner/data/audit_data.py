"""Validate every transition, set independence, physical goal and aggregation."""

import argparse
import collections
import gzip
import json
from pathlib import Path
import numpy as np
from cube_graph import GOAL, PERMS, ETYPE, apply, solved, statekey


def build(root):
    collections.defaultdict(dict)
    stats = {}
    canonical = {}
    for source in ("human", "synthetic"):
        with np.load(root / (source + "_states.npz")) as ds:
            matrices = {k: ds[k] for k in ds.files}
        rows = list(
            map(json.loads, gzip.open(root / (source + "_trajectories.jsonl.gz"), "rt"))
        )
        offset = 0
        starts = collections.defaultdict(set)
        people = collections.defaultdict(set)
        record_origins = collections.Counter()
        stage_labels = collections.Counter()
        action_labels = collections.Counter()
        skill_by_split = collections.defaultdict(collections.Counter)
        ca = collections.Counter()
        views = 0
        for i, r in enumerate(rows):
            acts = np.asarray(r["actions"])
            T = len(acts)
            ix = slice(offset, offset + T)
            poses = matrices["state"][ix]
            out = np.take_along_axis(poses, PERMS[acts], axis=1)
            assert (
                np.array_equal(matrices["move"][ix], acts)
                and np.array_equal(matrices["stage"][ix], r["stages"])
                and np.array_equal(matrices["stage_origin"][ix], r["stage_origin"])
            )
            assert (
                np.all(matrices["solve_id"][ix] == i)
                and np.all(matrices["remaining"][ix] == np.arange(T, 0, -1))
                and np.all(matrices["split"][ix] == r["split_id"])
            )
            assert (
                len(poses)
                and np.array_equal(poses[0], apply(GOAL, r["scramble_moves"]))
                and np.array_equal(out[:-1], poses[1:])
                and solved(out[-1])
                and not solved(poses[0])
            )
            offset += T
            k = statekey(poses[0])
            starts[r["split"]].add(k)
            people[r["split"]].add(r.get("athlete"))
            skill_by_split[r["split"]][r.get("sub8", -1)] += 1
            record_origins[r["id"].split("-")[0]] += 1
            ca[r["split"]] += T
            stage_labels.update(r["stages"])
            action_labels.update(r["action_origin"])
            views += r.get("explicit_rotations", 0)
        assert offset == len(matrices["state"])
        assert sum(len(v) for v in starts.values()) == len(set.union(*starts.values()))
        if source == "human":
            assert sum(len(v) for v in people.values()) == len(
                set.union(*people.values())
            )
        canonical[source] = set.union(*starts.values())
        stats[source] = {
            "source_records": record_origins,
            "solves": len(rows),
            "transitions": offset,
            "distinct_starts": len(canonical[source]),
            "split_unique_starts": {k: len(v) for k, v in starts.items()},
            "stages_actions": stage_labels,
            "action_origins": action_labels,
            "explicit_rotation_records_total": views,
            "skill_solves": {k: dict(v) for k, v in skill_by_split.items()},
        }
    bench = list(
        map(json.loads, (root / "wca_benchmark.jsonl").read_text().splitlines())
    )
    train = list(
        map(json.loads, (root / "wca_pretraining.jsonl").read_text().splitlines())
    )
    bkeys = {statekey(apply(GOAL, r["scramble_moves"])) for r in bench}
    bcomp = {r["competition_id"] for r in bench}
    tcomp = {r["competition_id"] for r in train}
    assert (
        len(bkeys) == len(bench) == 240
        and not bcomp & tcomp
        and not canonical["human"] & canonical["synthetic"]
        and not bkeys & (canonical["human"] | canonical["synthetic"])
    )
    stats["wca_benchmark"] = {
        "starts": len(bkeys),
        "competitions": len(bcomp),
        "synthetic_training_competitions": len(tcomp),
        "intersection_with_training_or_judge_under_proper_rotations": 0,
    }
    stats["graph"] = {
        "nodes": 54,
        "edges": len(ETYPE),
        "face_edges": int((ETYPE == 0).sum()),
        "cubie_edges": int((ETYPE == 1).sum()),
        "features": 60,
    }
    (root / "data_audit.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    a = ap.parse_args()
    build(a.root)
