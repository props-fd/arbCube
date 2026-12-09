"""Recover seven CFOP stage labels and exact orientation-sensitive human trajectories."""

import argparse
import gzip
import hashlib
import json
import re
import unicodedata
import zipfile
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
from cube_graph import P, NORMALS, GOAL, PERMS, actions, apply, lex, solved, statekey
from write_states import save, encode

SPLITS = ["train", "validation", "test", "judge"]
rank = {2: 3, 3: 2, 1: 1, 0: 0}


def norm(s):
    return " ".join(
        sorted(
            re.findall(
                "[a-z0-9]+",
                "".join(
                    c
                    for c in unicodedata.normalize(
                        "NFKD", re.sub(r"\([^)]*\)", "", s or "").casefold()
                    )
                    if not unicodedata.combining(c)
                ),
            )
        )
    )


def fold(athlete):
    n = (
        int.from_bytes(
            hashlib.sha256(("cs224w-cfop-v1|" + athlete).encode()).digest()[:8], "big"
        )
        % 100
    )
    return 0 if n < 65 else 1 if n < 75 else 2 if n < 87 else 3


def direct(label, nextpair):
    s = label.casefold().strip()
    nums = [int(x) for x in re.findall(r"([1-4])(?:st|nd|rd|th)", s)]
    if "inspection" in s or s.startswith("insp"):
        return 0, nextpair, 0
    if "cross" in s:
        return (
            0,
            max(
                nextpair,
                1
                + min(
                    3, s.count("xcross") + int("xxcross" in s) + int("xxxcross" in s)
                ),
            ),
            0,
        )
    if nums and ("pair" in s or "f2l" in s):
        return min(nums), max(max(nums) + 1, nextpair), 0 if len(nums) == 1 else 1
    if any(
        x in s
        for x in [
            "zbls",
            "zb ls",
            "vls",
            "winter variation",
            "last slot",
            "ols",
            "f2l 4",
        ]
    ):
        return 4, 5, 0
    if (
        "f2l" in s or "pair" in s or re.match(r"^[wygbor]{2}(?:\b|/)", s)
    ) and nextpair <= 4:
        return nextpair, nextpair + 1, 1
    if any(
        x in s
        for x in ["pll", "auf", "ppll", "eperm", "gperm", "j perm", "t perm", "u perm"]
    ):
        return 6, 5, 0
    if "oll" in s and "zbll" not in s:
        return 5, 5, 0
    return None, nextpair, 2


# Precompute the physical cross and two-layer goal predicates for any base color.
GROUP = {tuple(p): np.flatnonzero(np.all(P == p, axis=1)) for p in P}
edge = [v for v in GROUP.values() if len(v) == 2]
corner = [v for v in GROUP.values() if len(v) == 3]
cf = np.array(
    [[j for j, piece in enumerate(edge) if i in GOAL[piece]] for i in range(6)]
)
pairs = []
for i, normal in enumerate(NORMALS):
    n = np.array(normal)
    ps = []
    for j, c in enumerate(corner):
        if i not in GOAL[c]:
            continue
        e = GROUP[tuple(P[c[0]] - n)]
        ps.append((j, next(k for k, z in enumerate(edge) if np.array_equal(z, e))))
    pairs.append(ps)
pairs = np.array(pairs)


def physical(steps):
    states = np.asarray(steps)
    cent = states[:, 4::9]
    correct = states == np.repeat(cent, 9, axis=1)
    ce = np.all(correct[:, np.array(edge)], axis=-1)
    cc = np.all(correct[:, np.array(corner)], axis=-1)
    cross = ce[:, cf].sum(2)
    f2 = (ce[:, pairs[:, :, 1]] & cc[:, pairs[:, :, 0]]).sum(2)
    up = np.roll(np.all(correct.reshape(-1, 6, 9), axis=2), 3, axis=1)
    order = np.argsort(cent, axis=1)
    co = np.take_along_axis(cross, order, axis=1)
    fs = np.take_along_axis(f2, order, axis=1)
    uo = np.take_along_axis(up, order, axis=1)
    face = (co + 2 * (co == 4) + fs).sum(0).argmax()
    prog = np.where(co[:, face] < 4, 0, np.minimum(fs[:, face] + 1, 5))
    prog = np.where(
        (fs[:, face] == 4) & (co[:, face] == 4), np.where(uo[:, face], 6, 5), prog
    )
    # A stage can temporarily disturb the cross or an earlier pair. Read completed milestones monotonically.
    return np.maximum.accumulate(prog).tolist()


def read_trace(r):
    setup = actions(lex(r["scramble"]))
    s = apply(GOAL, setup)
    start = s.copy()
    turns = []
    origins = []
    stages = []
    stage_origin = []
    trajectory = []
    nextpair = 1
    explicit = 0
    for line in r["text"].splitlines():
        src, _, label = line.partition("//")
        ts = lex(src)
        if not ts:
            continue
        stage, nextpair, k = direct(label, nextpair)
        ms, origin = encode(ts)
        explicit += sum(1 for name, _ in ts if name in "xyz")
        for m in ms:
            trajectory.append(s)
            s = s[PERMS[m]]
        turns.extend(ms)
        origins.extend(origin)
        stages.extend([stage] * len(ms))
        stage_origin.extend([k] * len(ms))
    if solved(start) or not turns or not solved(s):
        raise ValueError("replay")
    if any(t is None for t in stages):
        guessed = physical(trajectory)
        prev = 0
        following = 6
        nearest = []
        for p in reversed(stages):
            if p is not None:
                following = p
            nearest.append(following)
        for i in range(len(stages)):
            if stages[i] is None:
                stages[i] = max(prev, min(nearest[-i - 1], guessed[i]))
            else:
                prev = stages[i]
    return setup, turns, origins, stages, stage_origin, explicit, start


def build(files, wca, prior, out):
    previous = {r["id"]: r for r in map(json.loads, gzip.open(prior, "rt"))}
    name_ids = defaultdict(set)
    for row in previous.values():
        if row["wca_id"]:
            name_ids[norm(row["solver"])].add(row["wca_id"])
    with zipfile.ZipFile(wca) as z:
        by_wca = {
            s[1].decode(): int(s[0])
            for line in z.open("WCA_export_ranks_average.tsv")
            if b"\t333\t" in line
            for s in [line.split(b"\t")]
        }
    rows = []
    rejections = Counter()
    blocked = set()
    for line in (out / "wca_benchmark.jsonl").read_text().splitlines():
        blocked.add(statekey(apply(GOAL, json.loads(line)["scramble_moves"])))
    for file in sorted(files.glob("chunk-*.json")):
        for r in json.loads(file.read_text())["solves"]:
            if (r.get("puzzle"), r.get("method")) != ("3x3", "CFOP"):
                continue
            if not r.get("scramble") or not r.get("text"):
                rejections["missing"] += 1
                continue
            try:
                s, aa, orig, st, so, view, start = read_trace(r)
            except (ValueError, KeyError) as e:
                rejections[str(e)] += 1
                continue
            key = statekey(start)
            if key in blocked:
                rejections["WCA benchmark overlap"] += 1
                continue
            ids = name_ids[norm(r["solver"])]
            wcaid = previous.get(r["key"], {}).get("wca_id") or (
                next(iter(ids)) if len(ids) == 1 else None
            )
            who = wcaid or ("name:" + norm(r["solver"]))
            split = fold(who)
            pb = by_wca.get(wcaid)
            rows.append(
                dict(
                    id=r["key"],
                    source=r.get("url") or "https://reco.nz/solve/" + str(r["id"]),
                    reconstructor=r.get("reconstructor"),
                    solver=r["solver"],
                    athlete=who,
                    wca_id=wcaid,
                    source_time_seconds=r.get("time"),
                    skill_pb_average_cs=pb,
                    sub8=-1 if pb is None else int(pb < 800),
                    competition=r.get("competition"),
                    comp_wca_id=r.get("compWcaId"),
                    date=r.get("date"),
                    scramble_moves=s,
                    actions=aa,
                    stages=st,
                    action_origin=orig,
                    stage_origin=so,
                    explicit_rotations=view,
                    split_id=split,
                    split=SPLITS[split],
                    symmetry_key=key.hex(),
                )
            )
    # A source solve often appears in both mirrors. Preserve alternate humans on a shared scramble within a split.
    best = {}
    seen = set()
    final = []
    for r in rows:
        k = r["symmetry_key"]
        best[k] = max(best.get(k, -1), rank[r["split_id"]])
    for r in rows:
        unique = (r["athlete"], r["symmetry_key"])
        if rank[r["split_id"]] < best[r["symmetry_key"]]:
            rejections["shared start across splits"] += 1
            continue
        if unique in seen:
            rejections["duplicate person and start"] += 1
            continue
        seen.add(unique)
        final.append(r)
    # Deterministic records assist audit/training; exclusion rules do not use model results.
    final.sort(key=lambda r: (r["split_id"], r["id"]))
    fingerprint = json.dumps(
        {
            "splits": dict(Counter(r["split"] for r in final)),
            "people": {
                s: len({r["athlete"] for r in final if r["split"] == s}) for s in SPLITS
            },
            "actions": {
                s: sum(len(r["actions"]) for r in final if r["split"] == s)
                for s in SPLITS
            },
            "athlete_skill": dict(Counter(str(x["sub8"]) for x in final)),
            "stage_label_origin": dict(
                Counter(k for r in final for k in r["stage_origin"])
            ),
            "rejections": rejections,
        },
        indent=2,
    )
    (out / "human_counts.json").write_text(fingerprint)
    save(final, out, "human")
    print(fingerprint)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("chunks", type=Path)
    p.add_argument("wca", type=Path)
    p.add_argument("previous", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    build(a.chunks, a.wca, a.previous, a.out)
