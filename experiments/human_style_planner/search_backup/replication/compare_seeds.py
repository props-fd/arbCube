"""Compare three independent fits and equal-weight ensembles on the same official starts."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.special import softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from assess import make_scores
from train_tree import arrays
from experiment import interval

SEEDS = (718, 719, 720)
WIDTH = {"tree": 20, "rewired": 20, "sorted_shared": 48}


def joint_interval(delta, clusters):
    # Resample paired seeds and competition clusters. With only three seeds the seed inference is exploratory.
    count = np.bincount(clusters)
    sums = np.stack([np.bincount(clusters, weights=row) for row in delta])
    r = np.random.default_rng(67209)
    boot = []
    for block in range(12):
        subset = r.integers(0, len(count), size=(250, len(count)))
        picked = r.integers(0, delta.shape[0], size=(250, delta.shape[0]))
        total = sums[:, subset].sum(-1).T
        numer = np.take_along_axis(total, picked, 1).mean(1)
        boot.extend(numer / count[subset].sum(1))
    return dict(mean=float(delta.mean()), ci=np.quantile(boot, [0.025, 0.975]).tolist())


def main(cache):
    x, y = arrays(cache, "large")
    rows = json.loads((cache / "large_rows.json").read_text())
    previous = list(csv.DictReader((HERE.parent / "results/per_start.csv").open()))
    assert [r["id"] for r in rows] == [r["id"] for r in previous]
    cluster = np.unique([r["competition"] for r in rows], return_inverse=True)[1]
    hits = {}
    ensemble = {}
    result = {}
    for kind, width in WIDTH.items():
        member = []
        fits = []
        targets = []
        for seed in SEEDS:
            loc = HERE.parent / "results" if seed == SEEDS[0] else HERE
            name = f"{kind}_d3_w{width}_s{seed}"
            fit = json.loads((loc / f"{name}.json").read_text())
            meta = torch.load(loc / f"{name}.pt", map_location="cpu", weights_only=True)
            assert fit["train"] == 49999 and meta["seed"] == seed
            p = softmax(make_scores(name, loc, "cpu")(x), axis=-1)
            member.append(p)
            hit = y[np.arange(len(y)), p.argmax(1)].astype(int)
            targets.append(hit)
            fits.append(
                dict(
                    seed=seed,
                    epoch=meta["epoch"],
                    parameters=fit["parameters"],
                    device=fit["device"],
                    train=fit["train"],
                    updates=fit["updates"],
                    correct=int(hit.sum()),
                    accuracy=float(hit.mean()),
                )
            )
        np.testing.assert_equal(targets[0], np.array([int(r[kind]) for r in previous]))
        ensemble[kind] = y[np.arange(len(y)), np.mean(member, axis=0).argmax(1)].astype(
            int
        )
        hits[kind] = np.stack(targets)
        rates = hits[kind].mean(1)
        result[kind] = dict(
            fits=fits,
            seed_mean=float(rates.mean()),
            seed_sample_sd=float(rates.std(ddof=1)),
            ensemble_correct=int(ensemble[kind].sum()),
            ensemble_accuracy=float(ensemble[kind].mean()),
        )
    paired = {}
    for kind in WIDTH:
        if kind == "tree":
            continue
        delta = hits["tree"] - hits[kind]
        paired[kind] = dict(
            by_seed={seed: interval(diff, cluster) for seed, diff in zip(SEEDS, delta)},
            ensemble=interval(ensemble["tree"] - ensemble[kind], cluster),
            joint_seed_competition=joint_interval(delta, cluster),
        )
    for kind in ["classical3", "boosted", "flat", "shared"]:
        ref = np.array([int(r[kind]) for r in previous])
        paired[kind] = dict(ensemble=interval(ensemble["tree"] - ref, cluster))
    with (HERE / "official.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            ["id", "competition", *[f"{k}_{s}" for k in WIDTH for s in SEEDS], *WIDTH]
        )
        for i, r in enumerate(rows):
            w.writerow(
                [
                    r["id"],
                    r["competition"],
                    *[h[i] for k in WIDTH for h in hits[k]],
                    *[ensemble[k][i] for k in WIDTH],
                ]
            )
    out = dict(
        n=len(rows),
        competitions=int(cluster.max() + 1),
        aggregation="uniform per-seed action probabilities",
        models=result,
        paired=paired,
    )
    (HERE / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    torch.set_num_threads(2)
    main(p.parse_args().cache)
