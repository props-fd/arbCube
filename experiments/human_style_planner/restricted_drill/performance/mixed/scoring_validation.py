"""Verify live CPU inference against archived panel scores for every selected method."""

from pathlib import Path
import numpy as np
import sys
import torch
from depth_live import init_policy as depthpolicy
from model import init_policy as single
from classical_live import init_policy as classical, init_symmetry_ceiling
from symmetry_policy import init_policy as sym


def main(root, drill):
    src = np.load(drill / "dataset/test.npz")
    n = 48
    b = np.repeat(src["board"][:n], 4)
    g = np.tile(np.arange(4), n)
    base = src["x"][:n].reshape(-1, 6, 7, 2)
    tests = [
        ("compact hand", classical("compact"), root / "classical/hand_scores.npy"),
        ("compact boost", classical("boost"), root / "classical/boost2_scores.npy"),
        ("reallocated hand", classical("reallocated"), root / "classical/memory_3.npy"),
        (
            "large symmetry hand",
            init_symmetry_ceiling(3),
            root / "classical/large_sym_near_test.npy",
        ),
        ("symmetry graph", sym(root / "sym/graph.pt"), root / "sym/graph_scores.npy"),
    ]
    for out, size in [("big_results", 3), ("budget_curriculum", "balanced")]:
        for kind in ("graph", "shared", "rewired"):
            path = root / out / (kind + "_near.npy")
            if path.exists():
                tests.append(
                    (
                        out + " " + kind,
                        depthpolicy(root / out / (kind + ".pt"), size=size),
                        path,
                    )
                )
    for out, size in [
        ("big_controls", 3),
        ("depth_controls", 2),
        ("big_controls_reg", 3),
    ]:
        if (root / out / "selection.json").exists():
            for kind in ("hand", "boost"):
                tests.append(
                    (
                        out + " " + kind,
                        depthpolicy(kind=kind, controls=root / out, size=size),
                        root / out / (kind + "_near.npy"),
                    )
                )
    for name, fn, file in tests:
        p = fn(b, g, base)
        ref = np.load(file)[: len(b)]
        agree = (p.argmax(1) == ref.argmax(1)).mean()
        print(name, agree, flush=True)
        assert agree == 1.0


if __name__ == "__main__":
    torch.set_num_threads(2)
    main(Path(__file__).resolve().parent, Path(sys.argv[1]))
