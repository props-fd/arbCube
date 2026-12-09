"""Interpolated frequency action policy using target-conditioned pair states and observed grips."""

import argparse
import json
from pathlib import Path
import numpy as np
from features import HERE
from goal_policy import join


def grouping(d):
    st = d["state"]
    # Identity of each spatial orientation is the base-six encoding of its six center colors.
    grip = d["grip"] @ (6 ** np.arange(6, dtype=np.int64))
    # Keep one query per familiar canonical pose irrespective of athlete or solve identity.
    return [
        np.zeros(len(st), dtype=int),
        st,
        d["slot"] + 4 * st,
        (st + 576 * grip),
        d["slot"] + 4 * (st + 576 * grip),
    ]


def logprob(d, smooth):
    train = d["split"] == 0
    p = np.full((len(train), 18), 1 / 18.0)
    for raw in grouping(d):
        _, ix = np.unique(raw, return_inverse=True)
        n = np.zeros((ix.max() + 1, 18))
        np.add.at(n, (ix[train], d["target"][train]), 1)
        c = n[ix]
        p = (c + smooth * p) / (c.sum(1, keepdims=True) + smooth)
    return np.log(p[np.arange(len(p)), d["target"]])


def main(a):
    d = np.load(a.actions)
    raw = np.load(a.data)
    ids = {s: [join(raw, d, k, s) for k in [0, 1]] for s in (1, 2)}
    t = raw["label"][(raw["split"] == 1) & (raw["observed"] == 2)]
    v = np.concatenate([x[np.arange(len(x)), t] for x in ids[1]])
    sweep = []
    for alpha in [1.0, 3.0, 10.0, 30.0, 100.0]:
        q = logprob(d, alpha)
        loss = float(-q[v].mean())
        sweep.append((loss, alpha))
    _, alpha = min(sweep)
    q = logprob(d, alpha)
    for split, name in [(1, "val"), (2, "test")]:
        np.save(
            a.out / f"action_counts_{name}.npy",
            np.stack([q[i] for i in ids[split]], -1),
        )
    (a.out / "action_counts.json").write_text(
        json.dumps(dict(smoothing=alpha, validation_grid=sweep), indent=2) + "\n"
    )
    print(alpha, min(sweep)[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--actions", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    main(p.parse_args())
