"""Summarize paired held-out whole solves and independently verify the saved words."""

import argparse
import json
from pathlib import Path

import numpy as np
from benchmark import load_modules


HERE = Path(__file__).resolve().parent


def summarize(root, out):
    color, encode, load, replay, *_ = load_modules(root)

    Cube = load(root / "cubetransfer.zip")
    cubes = {d: Cube("3" * d) for d in (4, 5)}
    suites = [
        ("paths_4d", 4, "hybrid", "stickers"),
        ("paths_5d", 5, "hybrid", "square"),
        ("strong_test", 4, "stickers_w4_g0.75", "sum_w32_g0"),
    ]
    if (out / "time_test_5d.jsonl").is_file():
        match = json.loads((out / "time_selection_5d.json").read_text())
        suites.append(
            (
                "time_test_5d",
                5,
                "square_w4_g0.5",
                f"{match['classical']}_w{match['width']}_g0",
            )
        )
    if (out / "cache_test.jsonl").is_file() and len(
        (out / "cache_test.jsonl").read_text().splitlines()
    ) == 192:
        suites.append(("cache_test", 4, "graph_w32", "sum_w32"))
    if (out / "cache_confirmation_test.jsonl").is_file():
        c = json.loads((out / "cache_confirmation_selection.json").read_text())
        suites.append(("cache_confirmation_test", 4, "graph_w32", c["best"] + "_w32"))
    summary = {}
    for file, dim, a, b in suites:
        cube = cubes[dim]
        lookup = {encode(m): i for i, m in enumerate(cube.moves)}
        rows = [json.loads(s) for s in (out / f"{file}.jsonl").read_text().splitlines()]
        if (
            file == "cache_confirmation_test"
            and (out / "frame_stress_test.jsonl").is_file()
        ):
            extra = [
                json.loads(line)
                for line in (out / "frame_stress_test.jsonl").read_text().splitlines()
            ]
            assert len(extra) == len(rows)
            for row, added in zip(rows, extra):
                assert all(
                    added[k] == row[k] for k in ("case", "start", "walk", "scramble")
                )
                assert not (row["methods"].keys() & added["methods"].keys())
                row["methods"].update(added["methods"])
        assert len(rows) in (192, 384)
        modes = list(rows[0]["methods"])
        bits = []
        nums = []
        costs = []
        sizes = []
        examples = {}
        for row in rows:
            k = row["walk"]
            sizes.append(k)
            scramble = [lookup[t] for t in row["scramble"].split()]
            start = replay(cube, cube.solved, scramble)
            assert len(scramble) == k and color(start) == row["start"]
            bits.append([])
            nums.append([])
            costs.append([])
            for mode in modes:
                entry = row["methods"][mode]
                ans = entry["solution"]
                bits[-1].append(int(ans is not None))
                nums[-1].append(entry["expanded"])
                costs[-1].append(entry.get("seconds", entry.get("cpu_seconds")))
                if ans is not None:
                    seq = [lookup[t] for t in ans.split()]
                    assert len(seq) <= 12 and np.array_equal(
                        replay(cube, start, seq), cube.solved
                    )
                    if row["methods"][b]["solution"] is None and mode == a:
                        examples[k] = dict(
                            case=row["case"], scramble=row["scramble"], solution=ans
                        )
        B = np.array(bits)
        N = np.array(nums)
        T = np.array(costs)
        K = np.array(sizes)
        rng = np.random.default_rng(376231)
        draws = np.column_stack(
            [
                rng.choice(
                    np.flatnonzero(K == k), (20000, int((K == k).sum())), replace=True
                )
                for k in (6, 8, 10)
            ]
        )
        main = {}
        for i, mode in enumerate(modes):
            main[mode] = dict(
                solved=int(B[:, i].sum()),
                per_walk=[int(B[K == k, i].sum()) for k in (6, 8, 10)],
                expanded=int(N[:, i].sum()),
                cpu_seconds=float(T[:, i].sum()),
            )
        contrasts = {}
        for mode in modes:
            delta = B[:, modes.index(a)] - B[:, modes.index(mode)]
            estimate = float(delta.mean())
            boot = delta[draws].mean(-1)
            ci = np.quantile(boot, [0.025, 0.975]).tolist()
            contrasts[a + " minus " + mode] = dict(
                difference=estimate,
                ci95=ci,
                ci97_5=np.quantile(boot, [0.0125, 0.9875]).tolist(),
                win=int((delta > 0).sum()),
                loss=int((delta < 0).sum()),
            )
        if file == "cache_confirmation_test":
            first = "source_graph_w32"
            for mode in modes:
                delta = B[:, modes.index(first)] - B[:, modes.index(mode)]
                boot = delta[draws].mean(-1)
                contrasts[first + " minus " + mode] = dict(
                    difference=float(delta.mean()),
                    ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
                    ci97_5=np.quantile(boot, [0.0125, 0.9875]).tolist(),
                    win=int((delta > 0).sum()),
                    loss=int((delta < 0).sum()),
                )
        summary[file] = dict(
            n=len(rows),
            methods=main,
            contrasts=contrasts,
            examples=examples,
            verified_paths=int(B.sum()),
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for file, d in summary.items():
        print(
            file,
            {
                m: (v["solved"], round(v["cpu_seconds"], 1))
                for m, v in d["methods"].items()
            },
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    x = p.parse_args()
    summarize(x.root.resolve(), x.out)
