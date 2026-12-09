"""Check the compact C++ continuation graph against explicit turn-by-turn Python expansion."""

from pathlib import Path
import json
import numpy as np

from features import HERE, build, trees
from engine import TRANS, build as teacher, features


def check(cache):
    data = np.load(cache / "official.npz")
    values = np.load(HERE / "results/leaf_values.npy")
    selected = np.random.default_rng(801).choice(len(data["s"]), 32, replace=False)
    s = data["s"][selected]
    x = trees(build(), s, values, 3)
    lib = teacher()

    def leaf(y):
        h = y.max(-1)
        top = (y == h[..., None]).sum(-1)
        next_ = (y == h[..., None] - 1).sum(-1)
        codes = h.astype(np.int32) * 256 + top * 16 + next_
        return np.stack([h, y.mean(-1), top / 15, next_ / 15, values[codes]], axis=-1)

    for n, st in enumerate(s):
        for a in range(18):
            child = TRANS[np.arange(6), a, st]
            b_legal = [b for b in range(18) if b // 3 != a // 3]
            grand = TRANS[
                np.arange(6)[None, :], np.array(b_legal)[:, None], child[None, :]
            ]
            f = features(lib, grand)
            g = leaf(f[:, 18])
            np.testing.assert_allclose(x[n, a, :, 5:10], g, atol=2e-6)
            for j, b in enumerate(b_legal):
                roots = leaf(f[j, [c for c in range(18) if c // 3 != b // 3]])
                ranks = np.sort(roots, axis=0)
                wanted = [*ranks[[0, 1, 3, 7], 4], *ranks[[0, 1, 3], 0], ranks[0, 1]]
                np.testing.assert_allclose(x[n, a, j, 10:], wanted, atol=2e-6)
    print(
        f"Checked {len(s) * 18 * 15} legal second-turn neighborhoods and {len(s) * 18 * 15 * 15} third-turn leaves."
    )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True, type=Path)
    check(p.parse_args().cache)
