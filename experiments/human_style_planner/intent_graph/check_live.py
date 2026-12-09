"""Compare live two-turn inferences against the saved validation-selected model outputs."""

import argparse
import gzip
import json
import numpy as np
import torch
from features import HERE, ROOT
from recognize import predict


def main(args):
    raw = np.load(args.data)
    audit = np.load(args.out / "predictions.npz")
    ids = raw["id"]
    obs = raw["observed"]
    fold = raw["split"]
    test = np.flatnonzero(fold == 2)
    local = np.arange(len(test))
    loc = np.random.default_rng(448).choice(local, size=24, replace=False)
    lookup = {str(ids[test[j]]) for j in loc}
    with gzip.open(ROOT / "data/human_trajectories.jsonl.gz", "rt") as f:
        human = {r["id"]: r for r in map(json.loads, f) if r["id"] in lookup}
    start = raw["start"]
    now = raw["now"]
    cross = raw["cross"]
    for i in loc:
        r = test[i]
        person = human[str(ids[r])]
        items = predict(
            person["scramble_moves"],
            person["actions"][: int(now[r])],
            int(start[r]),
            str(cross[r]),
            args.out,
        )
        key = "graph" if not obs[r] else "graph + graph action likelihood"
        assert items[0]["slot"] == audit[key][i], (r, key)
        assert abs(sum(s["probability"] for s in items) - 1) < 0.00001
    print(f"{len(loc)} live decisions reproduce the archived model picks.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", type=type(HERE), default=HERE / "results")
    torch.set_num_threads(1)
    main(p.parse_args())
