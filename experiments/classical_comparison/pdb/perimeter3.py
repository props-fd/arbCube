"""Strong shared goal perimeter, all-child checks, classical compute-matched controls."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from benchmark import (
    CLASSICAL,
    MIXES,
    CubieTables,
    exclude,
    load_modules,
    neural,
    search,
)


HERE = Path(__file__).resolve().parent


def ball3(cube):
    goal = cube.solved.astype(np.uint8)
    tail = {goal.tobytes(): ()}
    front = [(goal, ())]
    for d in range(1, 4):
        newfront = []
        for state, suffix in front:
            for m, after in enumerate(state[cube.gather]):
                key = after.tobytes()
                if key not in tail:
                    out = (int(cube.inv[m]),) + suffix
                    tail[key] = out
                    if d < 3:
                        newfront.append((after, out))
        front = newfront
    return tail


def run(root, out):
    color, encode, load, replay, sample, _, FeatureMap, Policy = load_modules(root)
    cube = load(root / "cubetransfer.zip")("3333")
    torch.set_num_threads(1)
    t = time.process_time()
    net = neural(cube, root, FeatureMap, Policy)
    gps = time.process_time() - t
    t = time.process_time()
    pdb = CubieTables(cube)
    pts = time.process_time() - t
    t = time.process_time()
    tail = ball3(cube)
    bts = time.process_time() - t
    net.logits(cube.solved[None])
    seen = exclude(root, 4)
    for line in (out / "paths_4d.jsonl").read_text().splitlines():
        r = json.loads(line)
        pal = "aAbBcCdD"
        seen.add(hashlib.sha256(bytes(pal.index(c) for c in r["start"])).hexdigest())
    suites = {}
    for part, seed, n in [("validation", 6103712, 24), ("test", 6431691, 64)]:
        rows = []
        for k in (6, 8, 10):
            found = 0
            for state, word in sample(cube, k, n + 64, seed):
                key = hashlib.sha256(state.astype("uint8").tobytes()).hexdigest()
                if key in seen:
                    continue
                seen.add(key)
                found += 1
                rows.append(
                    (
                        state.astype("uint8"),
                        dict(
                            case=len(rows) + 1,
                            walk=k,
                            start=color(state),
                            scramble=" ".join(encode(cube.moves[a]) for a in word),
                            methods={},
                        ),
                    )
                )
                if found == n:
                    break
            assert found == n
        suites[part] = rows

    def trial(part, baseline, w, ww):
        name = f"{baseline}_w{ww}_g{w:g}"
        wins = parents = 0
        cost = 0
        for state, row in suites[part]:
            if name in row["methods"]:
                r = row["methods"][name]
                wins += r["solution"] is not None
                parents += r["expanded"]
                cost += r["cpu_seconds"]
                continue
            sol, n, seconds = search(
                cube, pdb, net, tail, state, baseline, w, width=ww, check_children=True
            )
            if sol is not None:
                assert np.array_equal(replay(cube, state, sol), cube.solved)
            row["methods"][name] = dict(
                solution=None
                if sol is None
                else " ".join(encode(cube.moves[a]) for a in sol),
                expanded=n,
                cpu_seconds=seconds,
            )
            wins += sol is not None
            parents += n
            cost += seconds
        print(part, name, wins, parents, round(cost, 3), flush=True)
        return wins, -parents, cost

    # Avoid counting lazy PyTorch setup in any method's recorded runtime.
    candidates = {b: trial("validation", b, 0, 4) for b in CLASSICAL}
    best = max(candidates, key=lambda n: candidates[n][:2])
    neural_score = trial("validation", "gnn", 1, 4)
    mixtures = {x: trial("validation", best, x, 4) for x in MIXES}
    mix = max(mixtures, key=lambda n: mixtures[n][:2])
    target_cpu = neural_score[2]
    wide = {}
    for b in CLASSICAL:
        for ww in (4, 8, 16, 32, 64, 128):
            score = candidates[b] if ww == 4 else trial("validation", b, 0, ww)
            if score[2] <= target_cpu:
                wide[b, ww] = score
            elif ww >= 8:
                break
    under = max(wide, key=lambda n: (wide[n][0], -wide[n][2])) if wide else (best, 4)
    widths = [ww for b, ww in wide if b == best]
    affordable = max(widths, default=4)
    meta = dict(
        best=best,
        selected_weight=mix,
        monolithic_classic_width=affordable,
        matched=list(under),
        neural_calibration_seconds=target_cpu,
        selected_wide_validation_cpu=wide.get(under, candidates[best])[2],
        preprocessing=dict(gnn=gps, single_piece=pts, goal_ball=bts),
        goal_states=len(tail),
    )
    (out / "strong_selection.json").write_text(json.dumps(meta, indent=2) + "\n")
    for part in ("validation", "test"):
        if part == "test":
            for b in CLASSICAL:
                trial(part, b, 0, 4)
            trial(part, "gnn", 1, 4)
            trial(part, best, mix, 4)
            trial(part, best, 0, affordable)
            trial(part, under[0], 0, under[1])
        (out / f"strong_{part}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for _, r in suites[part])
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    run(a.root.resolve(), a.out)
