"""Show shortest whole-cube routes for a stored physical board under four allowed command sets."""

import argparse
import json
from pathlib import Path
import numpy as np
from prepare import HERE


def main(args):
    data = np.load(args.cache / f"{args.split}.npz")
    index = args.index
    if not 0 <= index < len(data["board"]):
        raise ValueError(f"Index must be in [0, {len(data['board']) - 1}]")
    labels = ["U", "U2", "U'", "R", "R2", "R'"]
    inv = np.array([2, 1, 0, 5, 4, 3])
    solution = data["routes"][index]
    ds = data["d"][index]
    scr = inv[solution[3, : ds[3]][::-1]]
    record = {
        "board": str(data["board"][index]),
        "scramble": " ".join(labels[m] for m in scr),
        "rules": [],
    }
    for g in range(4):
        moves = solution[g, : ds[g]]
        record["rules"].append(
            {
                "legal": " ".join(
                    labels[m] for m in range(6) if m % 3 != 1 or g & (1 << (m // 3))
                ),
                "commands": int(ds[g]),
                "solution": " ".join(labels[m] for m in moves),
            }
        )
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--split", default="test", choices=("train", "validation", "test"))
    p.add_argument("--index", type=int, default=0)
    main(p.parse_args())
