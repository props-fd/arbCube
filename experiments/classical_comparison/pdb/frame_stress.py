"""Compare the cached 3D GNN with independently developed frame and joint-pattern baselines."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from benchmark import load_modules

HERE = Path(__file__).resolve().parent


def run(root, out):
    color, encode, load, replay, *_ = load_modules(root)
    torch.set_num_threads(1)
    cube = load(root / "cubetransfer.zip")("3333")
    sys.path.insert(0, str(HERE.parent / "bonds"))
    from timed import Search

    t = time.perf_counter()
    planner = Search(cube)
    setup = time.perf_counter() - t
    samples = {}
    for part in ("validation", "test"):
        rows = []
        for line in (out / f"cache_confirmation_{part}.jsonl").read_text().splitlines():
            row = json.loads(line)
            state = np.array(
                ["aAbBcCdD".index(t) for t in row["start"]], dtype=np.uint8
            )
            rows.append(
                (
                    state,
                    {k: v for k, v in row.items() if k != "methods"} | dict(methods={}),
                )
            )
        samples[part] = rows

    def trial(part, method, temp):
        label = f"{method}_t{temp:g}"
        c = n = 0
        duration = 0
        for s, r in samples[part]:
            if label not in r["methods"]:
                sol, ne, dt = planner.solve(s, (method, 32, temp), 12, float("inf"))
                if sol is not None:
                    assert np.array_equal(replay(cube, s, sol), cube.solved)
                r["methods"][label] = dict(
                    solution=None
                    if sol is None
                    else " ".join(encode(cube.moves[a]) for a in sol),
                    expanded=ne,
                    cpu_seconds=dt,
                )
            el = r["methods"][label]
            c += int(el["solution"] is not None)
            n += el["expanded"]
            duration += el["cpu_seconds"]
        print(part, label, c, n, round(duration, 2), flush=True)
        return c, -n, duration

    opts = {
        (m, t): trial("validation", m, t)
        for m in ("hand", "local", "rigid", "edge")
        for t in (2.0, 6.0)
    }
    hand = max((k for k in opts if k[0] == "hand"), key=lambda k: opts[k][:2])
    best = max(opts, key=lambda k: opts[k][:2])
    (out / "frame_stress_selection.json").write_text(
        json.dumps(dict(hand=hand, best=best, setup_wall_s=setup), indent=2) + "\n"
    )
    for m, t in list(dict.fromkeys([hand, best, ("pair", 1.0)])):
        trial("test", m, t)
    for part, rows in samples.items():
        (out / f"frame_stress_{part}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for _, r in rows)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    run(a.root.resolve(), a.out)
