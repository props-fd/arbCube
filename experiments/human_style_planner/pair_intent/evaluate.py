"""Compare predictions on the same nontrivial human choices with paired athlete resampling."""

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def cluster(delta, athletes):
    ids, inv = np.unique(athletes, return_inverse=True)
    w = np.random.default_rng(8173).multinomial(
        len(ids), np.full(len(ids), 1 / len(ids)), size=6000
    )
    count = np.bincount(inv)
    sums = np.bincount(inv, weights=delta)
    bounds = np.quantile((w @ sums) / (w @ count), [0.025, 0.975])
    return [float(delta.mean()), *bounds.tolist()]


def main(args):
    d = np.load(args.data)
    test = d["split"] == 2
    meta = {
        k: d[k][test]
        for k in (
            "observed",
            "athlete",
            "stage",
            "id",
            "label",
            "available",
            "cross",
            "now",
        )
    }
    y = meta["label"]
    probs = {
        k: np.mean(
            [np.load(args.out / f"{k}_{seed}.npy") for seed in args.seeds], axis=0
        )
        for k in ("flat", "shared", "graph", "rewired")
    }
    probs["boosted"] = np.load(args.out / "boosted.npy")
    dist = d["features"][test, :, -5].astype(float)
    assert (dist == d["features"][test, :, 14]).all()
    best = np.where(meta["available"], dist, np.inf).min(1)
    close = (dist == best[:, None]) & meta["available"]
    probs["distance"] = close / close.sum(1, keepdims=True)
    report = {}
    for obs in (0, 2):
        ix = meta["observed"] == obs
        athletes = meta["athlete"][ix]
        labels = y[ix]

        def score(arm):
            if arm == "distance":
                return probs[arm][ix][
                    np.arange(ix.sum()), labels
                ]  # Expected success, ties broken uniformly.
            return (probs[arm][ix].argmax(1) == labels).astype(float)

        hit = {k: score(k) for k in probs}
        names, counts = np.unique(athletes, return_counts=True)
        major = names[np.argmax(counts)]
        report[str(obs)] = dict(
            test_cases=int(ix.sum()),
            athletes=len(names),
            solves=len(set(meta["id"][ix])),
            largest_athlete_rows=int(counts.max()),
            mean_candidates=float(meta["available"][ix].sum(1).mean()),
            accuracy={k: cluster(v, athletes) for k, v in hit.items()},
            graph_minus={
                k: cluster(hit["graph"] - v, athletes)
                for k, v in hit.items()
                if k != "graph"
            },
            without_largest={
                k: float(v[athletes != major].mean()) for k, v in hit.items()
            },
            equal_athlete_weight={
                k: float(np.mean([v[athletes == a].mean() for a in names]))
                for k, v in hit.items()
            },
            by_stage={
                str(s): {
                    k: float(v[meta["stage"][ix] == s].mean()) for k, v in hit.items()
                }
                for s in (1, 2, 3)
            },
        )
    with (args.out / "metrics.json").open("w") as f:
        json.dump(report, f, indent=2)
    np.savez_compressed(args.out / "decisions.npz", **meta, **probs)
    print({k: v["accuracy"] for k, v in report.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--seeds", type=int, nargs="+", default=[51, 224])
    main(p.parse_args())
