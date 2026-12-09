"""Compare classical and graph-based child ordering in the same optimal 4D solver."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from solver import Guide, OrientedPieces, backward_table, solve

HERE = Path(__file__).resolve().parent


def shortest_verified(cube, goal_ball, state, length):
    """Check no shorter word using independent two-sided BFS, then verify path separately."""
    first = goal_ball.get(state.tobytes())
    if first is not None:
        return len(first) == length
    r = length - 1 - 3
    if r <= 0:
        return True
    frontier = [state]
    seen = {state.tobytes()}
    for depth in range(1, r + 1):
        new = []
        for node in frontier:
            for child in node[cube.gather]:
                k = child.tobytes()
                if k in goal_ball:
                    return False
                if depth < r and k not in seen:
                    seen.add(k)
                    new.append(child)
        frontier = new
    return True


def bootstrap(rows, rng):
    summary = {}
    lengths = np.array([r["walk_length"] for r in rows])
    for key in ("expanded", "seconds"):
        raw = np.array([[r["classical"][key], r["graph"][key]] for r in rows])
        ix = np.column_stack(
            [
                rng.choice(np.where(lengths == d)[0], (8000, sum(lengths == d)))
                for d in np.unique(lengths)
            ]
        )
        totals = raw[ix].sum(axis=1)
        samples = 100 * (1 - totals[:, 1] / totals[:, 0])
        summary[key] = dict(
            classical_mean=float(raw[:, 0].mean()),
            graph_mean=float(raw[:, 1].mean()),
            reduction_percent=float(100 * (1 - raw[:, 1].sum() / raw[:, 0].sum())),
            ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
        )
    return summary


def main(root, nval, ntest):
    sys.path.insert(0, str(root / "experiments/dimension_transfer/solutions"))
    from puzzle import load_engine, color_string, encode_move, sample, replay

    torch.set_num_threads(1)
    cube = load_engine(root / "cubetransfer.zip")("3333")
    t = time.perf_counter()
    pdb = OrientedPieces(cube)
    table = backward_table(cube, 2)
    setup_s = time.perf_counter() - t
    guide = Guide(root, cube)
    timings = []
    seen = set()
    cohorts = {}
    for split, seed, n in (("val", 146182, nval), ("test", 396712, ntest)):
        data = []
        for d in (6, 7):
            for s, gen in sample(cube, d, n + 32, seed):
                s = s.astype(np.uint8)
                if s.tobytes() in seen:
                    continue
                seen.add(s.tobytes())
                data.append((s, gen, d))
                if sum(i[2] == d for i in data) == n:
                    break
        cohorts[split] = data
    val = cohorts["val"]

    def trial(config):
        rows = []
        for s, gen, d in val:
            result = solve(cube, pdb, table, guide, s, config, 8)
            assert cube.is_solved(replay(cube, s, result["ids"]))
            rows.append(result)
        rec = dict(
            config=config,
            expanded=sum(x["expanded"] for x in rows),
            seconds=sum(x["seconds"] for x in rows),
        )
        timings.append(rec)
        (HERE / "results/selection.json").write_text(
            json.dumps(timings, indent=2) + "\n"
        )
        print("val", rec, flush=True)
        return rec

    def choice(trials):
        return min(trials, key=lambda x: (x["expanded"], x["seconds"]))["config"]

    classic = choice([trial((m, 0, "all")) for m in ("sum", "square", "sum_stickers")])
    learned = choice(
        [
            trial((classic[0], w, scope))
            for scope in ("root", "all")
            for w in (0.25, 0.5, 1.0)
        ]
    )
    print("selected", classic, learned, flush=True)
    goal_ball = backward_table(cube, 3)
    rows = []
    with (HERE / "results/paths.jsonl").open("w") as out:
        for i, (s, gen, d) in enumerate(cohorts["test"]):
            row = dict(
                case=i + 1,
                walk_length=d,
                start=color_string(s),
                scramble=" ".join(encode_move(cube.moves[a]) for a in gen),
            )
            orders = [("classical", classic), ("graph", learned)]
            if i % 2:
                orders.reverse()
            for label, config in orders:
                result = solve(cube, pdb, table, guide, s, config, 8)
                ids = result.pop("ids")
                assert cube.is_solved(replay(cube, s, ids))
                row[label] = dict(
                    **result,
                    length=len(ids),
                    solution=" ".join(encode_move(cube.moves[a]) for a in ids),
                )
            length = row["classical"]["length"]
            assert length == row["graph"]["length"] and shortest_verified(
                cube, goal_ball, s, length
            )
            print(json.dumps(row), file=out, flush=True)
            rows.append(row)
            if i % 16 == 15:
                print("test", i + 1, flush=True)
    stats = dict(
        n=len(rows),
        classical=classic,
        graph=learned,
        pdb_and_perimeter_setup_seconds=setup_s,
        perimeter_size=len(table),
        verification_radius_three_size=len(goal_ball),
        exact_lengths=dict(Counter(r["classical"]["length"] for r in rows)),
        all=bootstrap(rows, np.random.default_rng(7563)),
        by_walk={
            d: bootstrap(
                [r for r in rows if r["walk_length"] == d],
                np.random.default_rng(3468 + d),
            )
            for d in (6, 7)
        },
    )
    (HERE / "results/summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--validation-per-depth", type=int, default=16)
    p.add_argument("--test-per-depth", type=int, default=64)
    args = p.parse_args()
    main(args.root.resolve(), args.validation_per_depth, args.test_per_depth)
