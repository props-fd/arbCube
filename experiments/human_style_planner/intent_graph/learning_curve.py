"""Compare action-conditioned networks when only a fraction of whole annotated solves is available."""

import argparse
import json
from pathlib import Path
import numpy as np
from features import HERE
from evaluate import cluster


def summarize(a):
    raw = np.load(a.data)
    mask = (raw["split"] == 2) & (raw["observed"] == 2)
    labels = raw["label"][mask]
    people = np.tile(raw["athlete"][mask], 2)
    result = {}
    for tag in ["full", "small"]:
        folder = a.out if tag == "full" else a.small
        values = {}
        for arm in ["graph", "flat", "shared", "rewired"]:
            files = sorted(folder.glob(f"action_{arm}_*_test.npy"))
            if not files:
                continue
            prob = np.mean([np.exp(np.load(f)) for f in files], 0)
            values[arm] = np.log(
                prob[np.arange(len(labels)), labels, :].T.ravel().clip(1e-12)
            )
        result[tag] = {
            "log_loss": {k: float(-v.mean()) for k, v in values.items()},
            "graph_nll_saving": {
                k: cluster(values["graph"] - v, people) for k, v in values.items()
            },
        }
    (a.out / "learning_curve.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--actions", required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--small", type=Path, default=HERE / "low_data")
    summarize(p.parse_args())
