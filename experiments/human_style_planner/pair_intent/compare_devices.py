"""Compare independent fits using the same input rows, model definitions, settings and seeds."""

import argparse
import json
from pathlib import Path

import numpy as np

from evaluate import cluster


def read_fit(directory, method, seeds):
    predictions = []
    updates = 0
    devices = set()
    for seed in seeds:
        path = directory / f"{method}_{seed}"
        with path.with_suffix(".json").open() as f:
            record = json.load(f)
        updates += record["optimizer_updates"]
        devices.add(
            (record["name"], record["gradient_device"], record["optimizer_device"])
        )
        predictions.append(np.load(path.with_suffix(".npy")))
    assert len(devices) == 1
    return np.mean(predictions, axis=0), updates, next(iter(devices))


def compare(args):
    with np.load(args.reference / "decisions.npz") as d:
        labels, athletes, observed, available = [
            d[k] for k in ("label", "athlete", "observed", "available")
        ]
    with np.load(args.data) as d:
        ids = d["split"] == 2
        for key, vals in [
            ("label", labels),
            ("athlete", athletes),
            ("observed", observed),
            ("available", available),
        ]:
            np.testing.assert_array_equal(d[key][ids], vals)
    reference, replica = {}, {}
    report = {"seeds": args.seeds, "models": {}, "by_observation": {}}
    for method in ["graph", "flat", "shared", "rewired"]:
        a, first_steps, first_devices = read_fit(args.reference, method, args.seeds)
        b, second_steps, second_devices = read_fit(args.replica, method, args.seeds)
        assert a.shape == b.shape == available.shape
        assert first_steps == second_steps
        assert (
            np.isfinite(a).all() and np.isfinite(b).all() and (b[~available] == 0).all()
        )
        assert "cuda" in second_devices[1] and "cuda" in second_devices[2]
        np.testing.assert_allclose(b.sum(1), 1, atol=2e-5)
        reference[method] = (a.argmax(1) == labels).astype(float)
        replica[method] = (b.argmax(1) == labels).astype(float)
        report["models"][method] = {
            "updates": second_steps,
            "reference_devices": first_devices,
            "replica_devices": second_devices,
        }
    for num in (0, 2):
        ix = observed == num
        who = athletes[ix]
        report["by_observation"][num] = {
            "gpu_accuracy": {k: cluster(v[ix], who) for k, v in replica.items()},
            "gpu_graph_minus": {
                k: cluster(replica["graph"][ix] - v[ix], who)
                for k, v in replica.items()
                if k != "graph"
            },
            "gpu_minus_cpu": {
                k: cluster(v[ix] - reference[k][ix], who) for k, v in replica.items()
            },
        }
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--replica", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[51, 224])
    compare(p.parse_args())
