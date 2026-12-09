"""Verify live graph probabilities against archived held-out natural decisions."""

import argparse
import gzip
import json
from pathlib import Path
import numpy as np
import torch
from predict import Recognizer, HERE


def main(a):
    d = dict(np.load(a.out / "predictions_transfer.npz"))
    r = Recognizer(a.project, a.out)
    sel = np.random.default_rng(2351).choice(len(d["id"]), 48, replace=False)
    ask = {}
    for i in sel:
        ask.setdefault(d["id"][i], []).append(i)
    error = 0
    example = None
    count = 0
    with gzip.open(a.project / "data/human_trajectories.jsonl.gz", "rt") as f:
        for row in map(json.loads, f):
            if row["id"] not in ask:
                continue
            for i in ask[row["id"]]:
                inds = np.flatnonzero(np.array(row["stages"]) == d["stage"][i])
                start = int(inds[0])
                first = next(j for j in inds if row["actions"][j] < 18)
                prefix = row["actions"][: first + 1]
                actual = r.predict(
                    row["scramble_moves"], prefix, start, str(d["cross"][i])
                )
                expected = np.exp(d["graph"][i])
                p = np.zeros(4)
                for z in actual:
                    p[z["slot"]] = z["probability"]
                assert np.argmax(p) == np.argmax(expected)
                error = max(error, float(np.max(np.abs(p - expected))))
                count += 1
                if example is None:
                    from features import cg

                    example = dict(
                        id=row["id"],
                        stage=int(d["stage"][i]),
                        cross=str(d["cross"][i]),
                        scramble=" ".join(cg.LABELS[m] for m in row["scramble_moves"]),
                        prefix=" ".join(cg.LABELS[m] for m in prefix),
                        start=start,
                        prediction=actual,
                        recorded_slot=int(d["y"][i]),
                    )
    assert count == len(sel) and error < 2e-5
    (a.out / "live_check.json").write_text(
        json.dumps(
            dict(stages=count, max_probability_error=error, example=example), indent=2
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=HERE.parent)
    p.add_argument("--out", type=Path, default=HERE / "results")
    torch.set_num_threads(1)
    main(p.parse_args())
