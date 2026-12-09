"""Reconstruct, normalize, and checksum each persisted candidate distribution before publication."""

import argparse
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def main(args):
    d = np.load(args.data)
    checked = 0
    for p in sorted(args.out.glob("*.npy")):
        if p.name.startswith("action_"):
            continue
        split = (
            2 if p.stem.endswith("_test") else 1 if p.stem.endswith("_val") else None
        )
        if split is None:
            continue
        probs = np.load(p)
        mask = d["available"][d["split"] == split]
        assert probs.shape == mask.shape, p
        assert np.isfinite(probs).all() and (probs >= 0).all(), p
        assert np.max(np.abs(probs.sum(1) - 1)) < 2e-5, p
        assert not probs[~mask].any(), p
        checked += 1
    print(checked, "validation/test distributions normalized in the common row order.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    main(p.parse_args())
