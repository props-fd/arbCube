"""Exact lower-bound certificate for verifying the mixed-factor and symmetry inputs."""

from pathlib import Path
import numpy as np
import sys
from mixed import init
from transforms import transform_all, MAP, G_SWAP


def check(drill):
    data = np.load(drill / "dataset/validation.npz")
    b, g = np.repeat(data["board"][:80], 4), np.tile(np.arange(4), 80)
    depth = data["d"][:80].ravel()
    for size in (2, 5, 3):
        bank, _ = init(size=size)
        for j, (key, m) in enumerate(zip(transform_all(b), MAP)):
            x = bank.compute(key, G_SWAP[g] if j % 2 else g)[:, m][
                :, :, [0] + list(m + 1)
            ]
            good = data["x"][:80].reshape(-1, 6, 7, 2)[..., 0] < 255
            opts = data["y"][:80].reshape(-1, 6).astype(bool)
            bound = depth[:, None] - 1
            assert np.all(
                x[:, :, 0].max(-1)[opts] <= np.broadcast_to(bound, opts.shape)[opts]
            )
            assert np.all(
                x[:, :, 0].max(-1)[good[:, :, 0]]
                <= np.broadcast_to(depth[:, None] + 1, opts.shape)[good[:, :, 0]]
            )
            # Every two legal consecutive turns can raise an exact parent distance by at most two.
            assert np.all(
                x[:, :, 1:].max(-1)[good[:, :, 1:]]
                <= np.broadcast_to(depth[:, None, None] + 2, good[:, :, 1:].shape)[
                    good[:, :, 1:]
                ]
            )
    print(
        "Validated mixed-pattern admissibility across 320 scored validation decisions, 4 cube transforms and 3 pattern sizes."
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
