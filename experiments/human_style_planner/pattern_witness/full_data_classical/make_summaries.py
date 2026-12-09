"""Cache the same 27 classical summaries as classical_witness.geometry in bounded memory."""

import argparse
from pathlib import Path
import sys
import numpy as np


def make(cache, work, pattern):
    sys.path.insert(0, str(pattern))
    from classical_witness import geometry

    work.mkdir(parents=True, exist_ok=True)
    for split in ("train", "additional", "validation", "extra", "official"):
        raw = np.load(cache / f"{split}-x.npy", mmap_mode="r")
        path = work / f"{split}-geometry.npy"
        out = np.lib.format.open_memmap(
            path, mode="w+", dtype="f4", shape=(len(raw), 18, 27)
        )
        for i in range(0, len(raw), 512):
            out[i : i + 512] = geometry(raw[i : i + 512])
        out.flush()
        print(split, len(out), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument(
        "--pattern", type=Path, default=Path(__file__).resolve().parent.parent
    )
    a = p.parse_args()
    make(a.cache, a.work, a.pattern)
