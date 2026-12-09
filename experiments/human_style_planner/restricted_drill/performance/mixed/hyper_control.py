"""Validate a symmetry-augmented classical memory ceiling alongside the four-piece graph."""

import argparse, json
from pathlib import Path
import numpy as np
from transforms import transform_all, MAP, G_SWAP
from mixed import init, features
from baseline import hand, measure


def evaluate(dat, lib):
    board = dat["board"]
    g = np.tile(np.arange(4), len(board))
    base = dat["x"].reshape(-1, 6, 7, 2)
    keys = transform_all(board)
    allparts = []
    for i, mm in enumerate(MAP):
        v = features(lib, np.repeat(keys[i], 4), G_SWAP[g] if i % 2 else g)
        allparts.append(v[:, mm][:, :, [0] + list(mm + 1)])
    a = np.concatenate(allparts + [base], -1)
    a[base[..., 0] == 255] = 255
    return a.astype("f4"), dat["y"].reshape(-1, 6)


def main(drill, deep):
    l, _ = init(size=3)
    inputs = [
        drill / "dataset/validation.npz",
        deep / "hard_val.npz",
        drill / "dataset/test.npz",
        deep / "hard_panel.npz",
    ]
    panels = [evaluate(np.load(k), l) for k in inputs]
    scores = []
    for w in (0.0, 0.1, 0.3, 0.65, 1.0):
        for gam in (0.5, 1.0, 1.5):
            for b in (0.0, 0.15, 0.5):
                p = (w, gam, b)
                va = [measure(hand(a, p), y) for a, y in panels[:2]]
                scores.append(((va[0] + 2 * va[1]) / 3, p))
    p = max(scores, key=lambda t: t[0])[1]
    r = {"params": p}
    for name, (x, y) in zip(["near_val", "far_val", "near_test", "far_test"], panels):
        s = hand(x, p)
        r[name] = measure(s, y)
        if name.endswith("test"):
            np.save("classical/large_sym_" + name + ".npy", s.astype("f4"))
    Path("classical/large_sym.json").write_text(json.dumps(r, indent=2))
    print(r, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("drill", type=Path)
    a.add_argument("deep", type=Path)
    v = a.parse_args()
    main(v.drill, v.deep)
