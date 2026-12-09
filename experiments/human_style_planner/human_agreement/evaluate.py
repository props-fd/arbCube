"""Compare frozen candidate plans with separate human recordings of identical starts."""
import argparse
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "human_agreement"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "assessment"))
from human_judge import canonical
from data.cube_graph import FACES, GOAL, apply
from data.cube_graph import NORMALS, P
# Use URFDLB row-major geometry throughout. The independent evaluator uses a
# different intra-face order and its integer sticker indices are not interchangeable.
edges = [np.flatnonzero((P == pos).all(1)) for pos in np.unique(P, axis=0) if np.count_nonzero(pos) == 2]
CROSS = [np.concatenate([slots for slots in edges if (P[slots[0]] @ normal) == 1]) for normal in NORMALS]


def load_humans():
    official = set(json.loads((ROOT / "assessment/official_reconz_ids.json").read_text()))
    with gzip.open(ROOT / "data/human_trajectories.jsonl.gz", "rt") as stream:
        for row in map(json.loads, stream):
            source, number = row["id"].split("-", 1)
            if (source == "reconz" and number in official) or (
                source == "cuberoot" and row.get("comp_wca_id") and "-3-3-" in row["source"]
            ):
                yield row


def human_cross(record, start):
    indices = [i for i, stage in enumerate(record["stages"]) if stage == 0]
    if not indices or record["stage_origin"][indices[-1]] != 0:
        return None
    state = apply(start, record["actions"][:indices[-1]+1])
    centers = state[4::9]
    matches = state == np.repeat(centers, 9)
    crosses = [int(centers[face]) for face, slots in enumerate(CROSS) if matches[slots].all()]
    return FACES[crosses[0]] if len(crosses) == 1 else None


def build():
    groups = defaultdict(list)
    counts = {key: Counter() for key in ("cross", "first_turn")}
    for row in load_humans():
        if row["split"] not in ("train", "test"):
            continue
        start = apply(GOAL, row["scramble_moves"])
        if row["split"] == "train":
            first = canonical(row["actions"])[0]
            counts["first_turn"][first] += 1
            cross = human_cross(row, start)
            if cross is not None:
                counts["cross"][cross] += 1
        else:
            groups[start.tobytes()].append(row)
    starts, references = [], []
    for state_key, rows in sorted(groups.items()):
        if len({r["athlete"] for r in rows}) < 2:
            continue
        assert len(rows) == len({r["athlete"] for r in rows})
        ident = hashlib.sha256(state_key).hexdigest()[:20]
        example = rows[0]
        starts.append({"id": ident, "scramble_moves": example["scramble_moves"],
                       "competition_id": example.get("comp_wca_id") or example["competition"]})
        for row in rows:
            moves = canonical(row["actions"])
            start = apply(GOAL, row["scramble_moves"])
            assert np.array_equal(apply(start, moves), GOAL)
            references.append({"id": ident, "solve_id": row["id"], "athlete": row["athlete"],
                               "cross": human_cross(row, start), "first_turn": moves[0], "turns": len(moves)})
    for name, records in [("starts", starts), ("references", references)]:
        (HERE / (name + ".jsonl")).write_text("".join(json.dumps(r) + "\n" for r in records))
    modes = {name: c.most_common(1)[0][0] for name, c in counts.items()}
    (HERE / "training_modes.json").write_text(json.dumps(modes, indent=2))
    print(len(starts), "distinct fixed-frame starts,", len(references), "recorded human solves")


def analyze(files):
    references = [json.loads(s) for s in (HERE / "references.jsonl").read_text().splitlines()]
    by_start = defaultdict(list)
    for row in references:
        by_start[row["id"]].append(row)
    methods = {"training_mode": {k: json.loads((HERE / "training_modes.json").read_text()) for k in by_start}}
    for file in files:
        for line in Path(file).read_text().splitlines():
            plan = json.loads(line)
            assert plan["verified"]
            key = plan["id"]
            method = methods.setdefault(plan["method"], {})
            assert key not in method
            method[key] = {"cross": plan["cross"], "first_turn": canonical(plan["moves"])[0]}
    assert all(set(v) == set(by_start) for v in methods.values())
    results = {}
    raw = []
    for metric in ["first_turn", "cross"]:
        per = defaultdict(list)
        for key, refs in sorted(by_start.items()):
            choices = [r[metric] for r in refs if r[metric] is not None]
            if len(choices) < 2:
                continue
            n = len(choices)
            votes = Counter(choices)
            human = sum(v*(v-1) for v in votes.values()) / (n*(n-1))
            matches = {m: votes[vals[key][metric]] / n for m,vals in methods.items()}
            for m,value in {**matches, "other_human": human}.items():
                per[m].append(value)
                raw.append(dict(id=key,outcome=metric,method=m,reference_count=n,score=value))
        nstarts=len(per["other_human"])
        if nstarts == 0:
            raise ValueError(f"No starts with two independently identifiable {metric} choices")
        boot = np.random.default_rng(22409).multinomial(nstarts,[1/nstarts]*nstarts, size=10000)
        def stats(x):
            x = np.asarray(x)
            return [float(x.mean()), *np.quantile(boot @ x / nstarts, [.025,.975]).tolist()]
        results[metric] = {"starts": nstarts, "means_and_ci": {m:stats(v) for m,v in per.items()},
            "paired_minus_trees": {m:stats(np.asarray(v)-per["boosted_tuned"]) for m,v in per.items()} if "boosted_tuned" in per else {}}
    counts = Counter(r["id"] for r in references)
    prior = {json.loads(s)["id"] for s in (ROOT/"assessment/human_benchmark.jsonl").read_text().splitlines()}
    results["coverage"] = {"starts":len(counts),"references":len(references),"athletes":len({r["athlete"] for r in references}),
        "records_overlapping_original_40":sum(r["solve_id"] in prior for r in references),
        "starts_overlapping_original_40":len({r["id"] for r in references if r["solve_id"] in prior}),
        "count_by_reconstructions_per_start":dict(Counter(counts.values()))}
    (HERE / "summary.json").write_text(json.dumps(results, indent=2))
    with (HERE / "per_start.csv").open("w") as f:
        w=csv.DictWriter(f, fieldnames=list(raw[0]));w.writeheader();w.writerows(raw)
    print(json.dumps(results,indent=1))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",action="store_true")
    parser.add_argument("plans",nargs="*", type=Path)
    args=parser.parse_args()
    if args.build: build()
    else: analyze(args.plans)
