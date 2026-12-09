"""Exploratory 320-update control on the original 32 examples and fixed test cases."""

import argparse
import json
from pathlib import Path

import numpy as np

from full_solve import Beam, Cube, RESULTS, SEEDS, apply_forward, build_goal, digest, rows


def run(size):
    from models.exposure import load_exposure_weights

    cube = Cube(size, 4)
    goal = build_goal(cube)
    weights = {(seed, arm): load_exposure_weights(size, seed, arm)
               for seed in SEEDS for arm in ("transfer", "scratch")}
    output = RESULTS / f"exposure_{size}.jsonl"
    decode = {t: i for i, t in enumerate(cube.tokens)}
    with output.with_suffix(".part").open("w") as f:
        for primary in rows(RESULTS / f"test_{size}.jsonl"):
            word = [decode[t] for t in primary["scramble"]]
            state = apply_forward(cube, cube.solved, word)
            assert digest(state) == primary["state_sha256"]
            beam = Beam(cube, goal)
            outcomes = []
            for (seed, arm), fit in weights.items():
                solution, expanded = beam.search(state, fit, primary["walk"] + 2)
                if solution is not None:
                    assert len(solution) <= primary["walk"] + 2
                    assert np.array_equal(apply_forward(cube, state, solution), cube.solved)
                outcomes.append(dict(budget=32, updates=320, seed=seed, arm=arm, expanded=expanded,
                                     solution=None if solution is None else [cube.tokens[a] for a in solution]))
            r = {k: v for k, v in primary.items() if k != "outcomes"}
            r["outcomes"] = outcomes
            print(json.dumps(r, separators=(",", ":")), file=f)
    output.with_suffix(".part").replace(output)


def summarize():
    rng = np.random.default_rng(306201)
    nboot = 10000
    seed_draw = rng.integers(3, size=(nboot, 3))
    boot_index = np.arange(nboot)[:, None]
    depths = json.loads((RESULTS / "selection.json").read_text())["lengths"]
    by_size = []

    def report(m, b):
        # m[updates, seed, arm]; b[resample, updates, seed, arm].
        gaps = m[:, :, 0] - m[:, :, 1]
        sampled = b[:, :, :, 0] - b[:, :, :, 1]

        def compare(observed, draws):
            fixed = draws.mean(axis=1)
            both = draws[boot_index, seed_draw].mean(axis=1)
            return dict(estimate=float(np.mean(observed)),
                        ci95=np.quantile(fixed, (0.025, 0.975)).tolist(),
                        two_way_ci95=np.quantile(both, (0.025, 0.975)).tolist())

        result = {}
        for i, count in enumerate([20, 320]):
            e = compare(gaps[i], sampled[:, i])
            e.update(transfer_rate=float(m[i, :, 0].mean()), scratch_rate=float(m[i, :, 1].mean()))
            result[f"steps{count}"] = e
        result["interaction320_minus20"] = compare(gaps[1] - gaps[0], sampled[:, 1] - sampled[:, 0])
        return result

    all_prob, all_draws = [], []
    total_verified = 0
    for size in (2, 3, 4, 5):
        cube = Cube(size, 4)
        decode = {t: i for i, t in enumerate(cube.tokens)}
        a = list(rows(RESULTS / f"test_{size}.jsonl"))
        b = list(rows(RESULTS / f"exposure_{size}.jsonl"))
        assert len(a) == len(b) == 192
        strata = {d: [] for d in depths}
        for x, y in zip(a, b):
            assert all(x[k] == y[k] for k in ("size", "walk", "case", "scramble", "state_sha256"))
            state = apply_forward(cube, cube.solved, [decode[t] for t in x["scramble"]])
            assert digest(state) == y["state_sha256"]
            for item in y["outcomes"]:
                if item["solution"] is not None:
                    assert len(item["solution"]) <= x["walk"] + 2
                    assert np.array_equal(apply_forward(cube, state, [decode[t] for t in item["solution"]]),
                                          cube.solved)
                    total_verified += 1
            pair = []
            for row in (x, y):
                lookup = {(t["seed"], t["arm"]): t["solution"] is not None for t in row["outcomes"]
                          if t["budget"] == 32}
                assert len(lookup) == 6
                pair.append([[lookup[s, method] for method in ("transfer", "scratch")] for s in SEEDS])
            strata[x["walk"]].append(pair)
        prob, draws = [], []
        for depth in depths:
            values = np.asarray(strata[depth], dtype=np.float64)
            assert values.shape == (64, 2, 3, 2)
            draw = rng.integers(len(values), size=(nboot, len(values)))
            prob.append(values.mean(axis=0))
            draws.append(values[draw].mean(axis=1))
        p, d = np.mean(prob, axis=0), np.mean(draws, axis=0)
        by_size.append(dict(size=size, **report(p, d)))
        all_prob.append(p)
        all_draws.append(d)

    out = dict(cases=768, model_case_runs=4608, verified_paths=total_verified, by_size=by_size,
               pooled=report(np.mean(all_prob, axis=0), np.mean(all_draws, axis=0)))
    (RESULTS / "exposure_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, choices=(2, 3, 4, 5))
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if args.summarize:
        summarize()
    elif args.size is not None:
        run(args.size)
    else:
        p.error("supply --size N or --summarize")
