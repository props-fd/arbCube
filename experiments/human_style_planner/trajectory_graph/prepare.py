"""Export only numerical cube, move, stage and split arrays for history-conditioned training."""

import argparse
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "model"))
from cubie_policy import geometry


def prepare(dest):
    with np.load(ROOT / "data/human_states.npz") as d:
        source = {
            k: d[k]
            for k in ("state", "move", "stage", "split", "solve_id", "remaining")
        }
    ids = source["solve_id"]
    keep = np.flatnonzero(source["split"] < 3)
    window = np.arange(4, 0, -1)
    address = keep[:, None] - window
    valid = (address >= 0) & (ids[address.clip(0)] == ids[keep, None])
    history = np.where(valid, source["move"][address.clip(0)], 27).astype("uint8")
    boards = source["state"][keep]
    centers = boards[:, 4::9]
    groups, pairs, ca, ea = geometry(True)
    _, rw, _, _ = geometry(False)
    cols = np.take_along_axis(centers.argsort(1), boards, axis=1)[:, groups]
    match = cols == groups // 9
    corners, edges = pairs.T
    fit = np.take_along_axis(
        cols[:, corners], ca[None, :, :], axis=2
    ) == np.take_along_axis(cols[:, edges], ea[None, :, :], axis=2)
    qual = np.concatenate(
        [
            fit,
            match[:, corners].all(-1, keepdims=True),
            match[:, edges].all(-1, keepdims=True),
        ],
        axis=2,
    )
    code = 36 * cols[:, :, 0] + 6 * cols[:, :, 1] + cols[:, :, 2]
    train = source["split"][keep] == 0
    counts = np.zeros((28, 28, 27))
    y = source["move"][keep]
    np.add.at(counts, (history[train, -2], history[train, -1], y[train]), 1)
    unigram = (np.bincount(y[train], minlength=27) + 1) / (train.sum() + 27)
    lower = counts.sum(0)
    unigram = (lower + 15 * unigram) / (lower.sum(1, keepdims=True) + 15)
    prior = np.log(
        (counts + 30 * unigram) / (counts.sum(2, keepdims=True) + 30)
    ).astype(np.float32)
    np.savez_compressed(
        dest,
        codes=code.astype("uint8"),
        centers=centers,
        quality=qual,
        history=history,
        split=source["split"][keep],
        move=y,
        stage=source["stage"][keep],
        prior=prior,
        pairs=pairs,
        rewired=rw,
        groups=groups,
        remaining=source["remaining"][keep],
    )
    print(len(keep), "decisions exported", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    prepare(p.parse_args().out)
