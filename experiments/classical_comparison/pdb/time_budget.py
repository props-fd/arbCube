"""Choose a classical beam width on validation within the hybrid's CPU cost, then test it."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from benchmark import CLASSICAL, CubieTables, load_modules, neural, search, starts


HERE = Path(__file__).resolve().parent


def run(root, out, d):
    color, encode, load, replay, sample, perimeter, F, P = load_modules(root)
    cube = load(root / "cubetransfer.zip")("3" * d)
    torch.set_num_threads(1)
    net = neural(cube, root, F, P)
    net.logits(cube.solved[None])
    pdb = CubieTables(cube)
    tail = perimeter(cube)
    suite = starts(cube, root, sample)
    sel = json.loads((out / f"selection_{d}d.json").read_text())
    records = {
        p: [
            dict(
                case=i + 1,
                walk=k,
                dimension=d,
                start=color(s),
                scramble=" ".join(encode(cube.moves[a]) for a in moves),
                methods={},
            )
            for i, (s, moves, k) in enumerate(rows)
        ]
        for p, rows in suite.items()
    }

    def trial(part, b, w, width):
        label = f"{b}_w{width}_g{w:g}"
        cnt = 0
        cost = 0.0
        for (s, _, _), r in zip(suite[part], records[part]):
            if label not in r["methods"]:
                sol, n, t = search(cube, pdb, net, tail, s, b, w, width=width)
                if sol is not None:
                    assert np.array_equal(replay(cube, s, sol), cube.solved)
                r["methods"][label] = dict(
                    solution=None
                    if sol is None
                    else " ".join(encode(cube.moves[a]) for a in sol),
                    expanded=n,
                    cpu_seconds=t,
                )
            entry = r["methods"][label]
            cost += entry["cpu_seconds"]
            cnt += entry["solution"] is not None
        print(d, part, label, cnt, round(cost, 2), flush=True)
        return cnt, cost

    hybrid = sel["classical"], sel["weight"], 4
    _, budget = trial("validation", *hybrid)
    options = {}
    for b in CLASSICAL:
        for width in (4, 8, 16, 32, 64, 128):
            n, t = trial("validation", b, 0, width)
            if t <= budget:
                options[b, width] = n, -t
            elif width >= 8:
                break
    winner = max(options, key=options.get)
    meta = dict(
        classical=winner[0],
        width=winner[1],
        validation_cpu_cap=budget,
        validation_selected_cost=-options[winner][1],
        dimension=d,
    )
    (out / f"time_selection_{d}d.json").write_text(json.dumps(meta, indent=2) + "\n")
    trial("test", *hybrid)
    trial("test", winner[0], 0, winner[1])
    trial("test", sel["classical"], 0, 4)
    for part in records:
        (out / f"time_{part}_{d}d.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in records[part])
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--dimension", type=int, choices=(4, 5), default=5)
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    run(a.root.resolve(), a.out, a.dimension)
