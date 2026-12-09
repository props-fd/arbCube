from pathlib import Path
import numpy as np, json
import sys


def make(folder, ids):
    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    k = 3
    for split in ("train", "validation", "test"):
        f = np.load("data2/" + split + ".npz")
        e = np.load("data5/" + split + ".npz")
        pieces = np.concatenate((e["x"][..., ids[:k]], f["x"][..., ids[k:]]), -1)
        # Repeat channels to use exactly the same encoder, with an equal weight for each pattern.
        x = np.tile(pieces, (1, 1, 1, 4))
        np.savez_compressed(
            folder / (split + ".npz"),
            x=x,
            base=f["base"],
            y=f["y"],
            d=f["d"],
            board=f["board"],
        )
    (folder / "schema.json").write_text(
        json.dumps(
            {
                "five_piece_ids": ids[:k],
                "four_piece_ids": ids[k:],
                "repeats": 4,
                "distance_bytes": 725760,
            }
        )
    )


if __name__ == "__main__":
    make(sys.argv[1], list(map(int, sys.argv[2:])))
