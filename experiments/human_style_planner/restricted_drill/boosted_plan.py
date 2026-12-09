"""Additional whole-route check against the trained boosted tree, with the same validation budget."""

import argparse
import ctypes as C
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from prepare import HERE, KEY, UINT, lib, transitions
from evaluate import freeze, load_models, interval
from hybrid_plan import GATES, WEIGHTS, INVERSE, Observations, bridge, plan, stats


def main(a):
    bank = lib(a.root)
    bank.next_board.argtypes = [C.c_uint64, C.c_int]
    bank.next_board.restype = C.c_uint64
    bank.visited_observations.argtypes = [KEY, UINT, C.c_int, UINT]
    bank.successors.argtypes = [KEY, C.c_int, KEY]
    _, pieces = transitions(a.root)
    goal = sum(int(p) << (5 * i) for i, p in enumerate(pieces))
    tables = bridge(bank, goal, 4)
    all_methods = load_models(a.out, freeze(a.out))
    methods = {k: all_methods[k] for k in ("classical", "boost")}
    val = np.load(a.cache / "validation.npz")
    n = 64
    b = np.repeat(val["board"][:n], 4)
    g = np.tile(np.arange(4), n)
    d = val["d"][:n].ravel()
    obs = Observations(bank, methods)
    candidates = []
    for gate in GATES:
        for w in WEIGHTS:
            p, x = plan(obs, tables, "boost", b, g, gate, w)
            candidates.append({"gate": gate, "weight": w, **stats(p, x, d)})
    pick = max(
        candidates, key=lambda r: (r["shortest"], r["solved"], -r["mean_expanded"])
    )
    rec = {"validation": candidates, "selected": pick, "test": {}}
    (a.out / "boosted_plan_choice.json").write_text(
        json.dumps({"validation": candidates, "selected": pick}, indent=2) + "\n"
    )
    test = np.load(a.cache / "test.npz")
    names = ["U", "U2", "U'", "R", "R2", "R'"]
    from cube import GOAL, apply

    for label, sl in [("original_64", slice(0, 64)), ("new_128", slice(64, 192))]:
        obs = Observations(bank, methods)
        n = len(test["board"][sl])
        b = np.repeat(test["board"][sl], 4)
        g = np.tile(np.arange(4), n)
        d = test["d"][sl].ravel()
        paths, x = plan(obs, tables, "boost", b, g, pick["gate"], pick["weight"])
        summ = stats(paths, x, d)
        old = [
            json.loads(line)
            for line in (a.out / f"hybrid_paths_{label}.jsonl").read_text().splitlines()
        ]
        lens = np.array([-1 if p is None else len(p) for p in paths])
        graph = np.array(
            [
                -1
                if item["solutions"]["graph"] is None
                else len(item["solutions"]["graph"].split())
                for item in old
            ]
        )
        for i, path in enumerate(paths):
            if path is not None:
                idx = sl.start + i // 4
                scr = np.array(INVERSE)[
                    test["routes"][idx, 3, : test["d"][idx, 3]][::-1]
                ].tolist()
                assert all(m % 3 != 1 or (int(g[i]) & (1 << (m // 3))) for m in path)
                assert np.array_equal(apply(GOAL, scr + list(path)), GOAL)
        summ["graph_minus_shortest"] = interval(
            ((graph == d).astype(int) - (lens == d).astype(int)).reshape(n, 4)
        )
        summ["graph_minus_solved"] = interval(
            ((graph >= 0).astype(int) - (lens >= 0).astype(int)).reshape(n, 4)
        )
        rec["test"][label] = summ
        with (a.out / f"boosted_paths_{label}.jsonl").open("w") as f:
            for row, path in zip(old, paths):
                f.write(
                    json.dumps(
                        {
                            "board": row["board"],
                            "grammar": row["grammar"],
                            "scramble": row["scramble"],
                            "boosted_solution": None
                            if path is None
                            else " ".join(names[m] for m in path),
                        }
                    )
                    + "\n"
                )
    (a.out / "boosted_plans.json").write_text(json.dumps(rec, indent=2) + "\n")
    print(pick, rec["test"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE.parent)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    with threadpool_limits(limits=2):
        main(p.parse_args())
