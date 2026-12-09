"""Evaluate every fixed handcrafted ordering on the final 1,024 starts."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch
from solver import solve

HERE = Path(__file__).resolve().parent


def run(root):
    sys.path.insert(0, str(root / "experiments/dimension_transfer/solutions"))
    from puzzle import encode_move, load_engine, replay

    sys.path.insert(0, str(HERE.parent / "bonds"))
    from compact import CompactSearch

    torch.set_num_threads(1)
    cube = load_engine(root / "cubetransfer.zip")("3333")
    engine = CompactSearch(cube)

    def f(s, name):
        if name in engine.single:
            return engine.native_score(s[None], name)[0]
        a = engine.fast.describe(s[None], False)[0]
        if name == "bonds":
            return a.sum(-1)
        if name == "frame":
            return a[:, 0]
        return a @ engine.cost[name]

    tags = ["bonds", "edge", "local", "rigid", "frame", "4d_compact1", "3d_compact1"]

    def one(s, tag):
        return solve(
            cube,
            engine.p,
            engine.goal,
            lambda state: f(state, tag),
            s,
            ("square", 1.0, "all"),
            8,
            3,
            True,
            engine.pair,
        )

    suite = [
        json.loads(l)
        for l in (HERE / "results/compact_paths.jsonl").read_text().splitlines()
    ]
    warm = cube.walks(1, 5, np.random.default_rng(6192))[0][0, -1].astype(np.uint8)
    for tag in tags:
        one(warm, tag)
    rows = []
    with (HERE / "results/hand_audit.jsonl").open("w") as file:
        for i, r in enumerate(suite):
            s = np.array(["aAbBcCdD".index(c) for c in r["start"]], dtype=np.uint8)
            row = {
                "case": r["case"],
                "start": r["start"],
                "scramble": r["scramble"],
                "walk_length": r["walk_length"],
            }
            order = tags[i % len(tags) :] + tags[: i % len(tags)]
            for rep in range(3):
                if rep == 2:
                    order = order[3:] + order[:3]
                for tag in order if rep != 1 else order[::-1]:
                    val = one(s, tag)
                    ids = val.pop("ids")
                    if rep == 0:
                        assert (
                            cube.is_solved(replay(cube, s, ids))
                            and len(ids) == r["4d_compact1"]["length"]
                        )
                        row[tag] = dict(
                            **val,
                            times=[val["seconds"]],
                            length=len(ids),
                            solution=" ".join(encode_move(cube.moves[j]) for j in ids),
                        )
                        if tag in r:
                            assert val["expanded"] == r[tag]["expanded"]
                    else:
                        assert val["expanded"] == row[tag]["expanded"]
                        row[tag]["times"].append(val["seconds"])
            for tag in tags:
                row[tag]["seconds"] = float(np.median(row[tag]["times"]))
            print(json.dumps(row), file=file, flush=True)
            rows.append(row)
    values = {
        k: {m: float(np.mean([r[k][m] for r in rows])) for m in ("expanded", "seconds")}
        for k in tags
    }
    rng = np.random.default_rng(27815)
    estimates = {}
    for model in ("4d_compact1", "3d_compact1"):
        estimates[model] = {}
        for metric in ("expanded", "seconds"):
            # Point estimate and each bootstrap draw allow the oracle to choose anew
            # the best of the five whole-cohort fixed classical ordering rules.
            x = np.array(
                [[r[k][metric] for k in tags[:5]] + [r[model][metric]] for r in rows]
            )
            totals = x.sum(0)
            values_boot = []
            for _ in range(16):
                idx = np.column_stack(
                    [
                        rng.integers(0, 512, (512, 512)),
                        rng.integers(512, 1024, (512, 512)),
                    ]
                )
                sums = x[idx].sum(1)
                values_boot.extend(100 * (1 - sums[:, -1] / sums[:, :5].min(1)))
            estimates[model][metric] = dict(
                oracle=tags[int(totals[:5].argmin())],
                reduction_percent=float(100 * (1 - totals[-1] / totals[:5].min())),
                ci97_5=np.quantile(values_boot, [0.0125, 0.9875]).tolist(),
            )
    result = dict(means=values, oracle_contrast=estimates)
    print(result, flush=True)
    (HERE / "results/hand_audit_summary.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    run(p.parse_args().root.resolve())
