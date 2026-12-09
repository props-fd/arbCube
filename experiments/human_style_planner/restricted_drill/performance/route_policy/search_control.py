"""Try a classical solver with the same piece tables, endgame and per-case graph lookup budget."""

import argparse, ctypes as C, gzip, json, sys, tempfile, subprocess
from pathlib import Path
import numpy as np


def main(a):
    root = a.drill.resolve()
    sys.path.insert(0, str(root))
    import prepare

    with tempfile.TemporaryDirectory() as t:
        so = Path(t) / "ida.so"
        subprocess.run(
            [
                "c++",
                "-std=c++17",
                "-O3",
                "-shared",
                "-fPIC",
                "-I",
                str(root),
                str(Path(__file__).with_name("budget_search.cpp")),
                "-o",
                str(so),
            ],
            check=True,
        )
        lib = C.CDLL(str(so))
    lib.setup_rules.argtypes = [prepare.INT, prepare.INT, C.c_int]
    lib.setup_rules(*prepare.transitions(root.parent), 4)
    from cube import GOAL, apply

    lib.run_budgeted.argtypes = [
        prepare.KEY,
        prepare.UINT,
        prepare.INT,
        C.c_int,
        prepare.INT,
        prepare.INT,
        prepare.UINT,
    ]
    names = ["U", "U2", "U'", "R", "R2", "R'"]
    inverse = np.array([2, 1, 0, 5, 4, 3])

    def word(path):
        return " ".join(names[m] for m in path)

    for n in ["test", "confirmation"]:
        path = a.out / n
        z = np.load(path / "graph.npz")
        original = np.load(
            (root / "dataset" if n == "test" else root / "performance/data")
            / (n + ".npz")
        )
        assert np.array_equal(original["board"], z["board"])
        b = np.repeat(z["board"], 4)
        g = np.tile(np.arange(4, dtype="u1"), len(b) // 4)
        d = z["d"]
        for mode in ["ida240", "ida_matched"]:
            budget = (
                np.full(len(b), 240, "i4")
                if mode == "ida240"
                else np.maximum(1, z["queries"].ravel().astype("i4") * 240)
            )
            count = np.zeros(len(b), "i4")
            length = np.zeros_like(count)
            tapes = np.zeros((len(b), 24), "u1")
            lib.run_budgeted(b, g, budget, len(b), count, length, tapes)
            assert (count <= budget).all()
            good = length >= 0
            assert np.array_equal(length[good], d.ravel()[good])
            with gzip.open(path / (mode + ".jsonl.gz"), "wt") as f:
                for j, bd in enumerate(z["board"]):
                    src = original["routes"][j]
                    scr = inverse[src[3, : d[j, 3]][::-1]]
                    start = apply(GOAL, scr)
                    for gg in range(4):
                        i = 4 * j + gg
                        route = tapes[i, : length[i]] if length[i] >= 0 else None
                        if route is not None:
                            assert all(
                                m % 3 != 1 or gg & (1 << (int(m) // 3)) for m in route
                            ) and np.array_equal(apply(start, route), GOAL)
                        f.write(
                            json.dumps(
                                {
                                    "board": int(bd),
                                    "grammar": gg,
                                    "scramble": word(scr),
                                    "solution": None if route is None else word(route),
                                    "shortest_reference": word(src[gg, : d[j, gg]]),
                                    "nodes": int(count[i]),
                                    "budget": int(budget[i]),
                                }
                            )
                            + "\n"
                        )
            np.savez_compressed(
                path / (mode + ".npz"),
                board=z["board"],
                d=d,
                novel=z["novel"],
                length=length.reshape(-1, 4),
                budget=budget,
                lookups=count,
            )
            print(n, mode, "solved and shortest", int(good.sum()), len(b), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--drill", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    main(ap.parse_args())
