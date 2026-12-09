"""Feature generation from board coordinates only, independent of shortest-path training labels."""

from pathlib import Path
import argparse
import numpy as np
from transforms import transform_all, MAP, G_SWAP
from mixed import init, features


def prepare(source, out, size):
    lib, _ = init(size=size)
    src = np.load(source)
    base = src["x"].reshape(-1, 6, 7, 2)
    board = src["board"]
    all_keys = transform_all(board)
    groups = np.tile(np.arange(4), len(board))
    x = np.empty((*base.shape[:-1], 34), "u1")
    for i in range(0, len(board), 384):
        n = min(384, len(board) - i)
        rr = slice(i * 4, (i + n) * 4)
        g = groups[rr]
        cb = base[rr]
        values = []
        for j, mm in enumerate(MAP):
            key = np.repeat(all_keys[j, i : i + n], 4)
            t = features(lib, key, G_SWAP[g] if j % 2 else g)
            values.append(t[:, mm][:, :, [0] + list(mm + 1)])
        vals = np.stack(values)
        mx = vals.max(0)
        total = np.sum(vals, axis=0, dtype="u2").astype("u1")
        x[rr] = np.concatenate((mx, total, cb), axis=-1)
        x[rr][cb[..., 0] == 255] = 255
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out, x=x, y=src["y"].reshape(-1, 6), d=src["d"].reshape(-1), board=board
    )
    print(out, len(board), out.stat().st_size, flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("source", type=Path)
    a.add_argument("dest", type=Path)
    a.add_argument("--size", type=int, default=2)
    v = a.parse_args()
    prepare(v.source, v.dest, v.size)
