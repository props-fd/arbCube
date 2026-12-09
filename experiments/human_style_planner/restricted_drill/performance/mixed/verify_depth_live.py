"""Check direct features from arbitrary cube coordinates against the training arrays."""

from pathlib import Path
import sys
import numpy as np
from depth_live import observation


def main(drill):
    src = np.load(drill / "dataset/validation.npz")
    n = 40
    b = np.repeat(src["board"][:n], 4)
    g = np.tile(np.arange(4), n)
    base = src["x"][:n].reshape(-1, 6, 7, 2)
    for size, d in [(2, "curriculum"), ("balanced", "balanced"), (3, "big")]:
        x = observation(b, g, base, size)
        assert np.array_equal(x, np.load(d + "/near_validation.npz")["x"][: len(x)])
        print(size, "directly-scored board features match precomputed data", len(x))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
