"""Exploratory control holding the number of target optimizer updates at 320."""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "exposure"


def filename(size, seed, method):
    return OUTPUT / f"side{size}_{method}_n32_steps320_seed{seed}.npz"


def load_exposure_weights(size, seed, method):
    with np.load(filename(size, seed, method)) as f:
        return {k: f[k] for k in f.files}


def run(sizes):
    sys.path.insert(0, str(HERE))
    import torch
    from scorer import ActionScorer, RESULTS, SEEDS, load_weights, save
    from train import Cube, evaluate, fit, graph_data, independent_walks

    torch.set_num_threads(1)
    OUTPUT.mkdir(exist_ok=True)
    for size in sizes:
        cube = Cube(size, 4)
        primary_ids = (RESULTS / f"target_{size}_ids.txt").read_text().splitlines()
        states, labels, ids = independent_walks(cube, 32, 803377 + size)
        hold, hold_labels, held_ids = independent_walks(cube, 256, 120774 + size, primary_ids[:1024])
        if ids != primary_ids[:32] or held_ids != primary_ids[1024:]:
            raise ValueError("Training or diagnostic states disagree with primary protocol")
        train_data = graph_data(cube, states, labels)
        hold_data = graph_data(cube, hold, hold_labels)

        def init(seed, method):
            torch.manual_seed(seed)
            model = ActionScorer(train_data[0].shape[-1])
            if method == "transfer":
                with np.load(RESULTS / f"source_{size}_seed{seed}.npz") as f:
                    model.load_state_dict({"first.weight": torch.from_numpy(f["w1"].T),
                                           "first.bias": torch.from_numpy(f["b1"]),
                                           "last.weight": torch.from_numpy(f["w2"][None])})
            return model

        rows = {}
        for seed in SEEDS:
            for method in ("transfer", "scratch"):
                # Check that restoring the initial state reproduces the main 20-update fit.
                check = init(seed, method)
                fit(check, train_data, 20, 64, 0.003, seed + 383)
                primary = load_weights(size, 32, seed, method)
                for weight, expected in ((check.first.weight, primary["w1"].T),
                                         (check.first.bias, primary["b1"]),
                                         (check.last.weight, primary["w2"][None])):
                    torch.testing.assert_close(weight.detach(), torch.from_numpy(expected),
                                               rtol=0.0, atol=0.0)
                model = init(seed, method)
                fit(model, train_data, 320, 64, 0.003, seed + 383)
                save(model, filename(size, seed, method))
                rows[f"{seed}-{method}"] = evaluate(model, hold_data)
        (OUTPUT / f"diagnostics_{size}.json").write_text(json.dumps(rows) + "\n")
        print(f"Completed side {size} and verified its six original 20-step fits", flush=True)


def summarize():
    rows = []
    for size in (2,3,4,5):
        records = json.loads((OUTPUT / f"diagnostics_{size}.json").read_text())
        seeds = (11,29,47)
        scores = {m:np.mean([records[f"{seed}-{m}"]["correct"] for seed in seeds], axis=0)
                  for m in ("transfer","scratch")}
        delta = scores["transfer"]-scores["scratch"]
        rng = np.random.default_rng(15003)
        boot = delta[rng.integers(len(delta), size=(10000,len(delta)))].mean(axis=1)
        rows.append({"side":size, "target_examples":32, "updates":320, "cases":len(delta),
                     "transfer":float(np.mean(scores["transfer"])), "scratch":float(np.mean(scores["scratch"])),
                     "difference":float(delta.mean()), "lo95":float(np.quantile(boot,0.025)),
                     "hi95":float(np.quantile(boot,0.975))})
    with (OUTPUT / "move_accuracy.csv").open("w",newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", nargs="+", type=int, default=[2,3,4,5])
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    if not args.summarize_only:
        run(args.sizes)
    if args.summarize_only or set(args.sizes) == {2,3,4,5}:
        summarize()
