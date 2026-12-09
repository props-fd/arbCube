"""Pool the same pattern-distance tables over four exact automorphisms of the two-face cube."""

from pathlib import Path
import numpy as np
import json, sys
from mixed import init, features
from budget_symmetry import images


def generate(drill, folder):
    folder.mkdir(exist_ok=True)
    lib, _ = init(size=2)
    inv = np.array([2, 1, 0, 5, 4, 3])
    swap = np.array([3, 4, 5, 0, 1, 2])
    gswap = np.array([0, 2, 1, 3])
    for fold in ("validation", "train", "test"):
        src = np.load(drill / "dataset" / (fold + ".npz"))
        base = src["x"].reshape(-1, 6, 7, 2)
        gs = np.tile(np.arange(4, dtype="u1"), len(src["board"]))
        keys = images(src, drill)
        shape = (len(gs), 6, 7, 16)
        x = np.zeros(shape, "u1")
        for i, (key, mapping) in enumerate(
            zip(keys, [np.arange(6), swap, inv, swap[inv]])
        ):
            f = features(lib, np.repeat(key, 4), gswap[gs] if i % 2 else gs)
            f = f[:, mapping][:, :, [0] + list(mapping + 1)]
            x = np.maximum(x, f)
        x[base[..., 0] == 255] = 255
        np.savez_compressed(
            folder / (fold + ".npz"),
            x=x,
            base=base,
            y=src["y"],
            board=src["board"],
            d=src["d"],
        )
        print(fold, flush=True)
    (folder / "schema.json").write_text(
        json.dumps(
            {
                "size": 2,
                "entries": 725760,
                "symmetry_queries": 4,
                "pool": "maximum for each factor over keep/swap/invert/both",
            }
        )
    )


if __name__ == "__main__":
    generate(Path(sys.argv[1]), Path(sys.argv[2]))
