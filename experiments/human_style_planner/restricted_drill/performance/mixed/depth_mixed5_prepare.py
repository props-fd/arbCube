"""Build depth curriculum from reallocating the same table storage to four patterns."""

from pathlib import Path
import sys, numpy as np
from mixed import init_custom, custom_features
from transforms import transform_all, MAP, G_SWAP
from deep_prepare import prepare


def go(source, dest):
    selection = [(5, 0), (5, 13), (5, 6), (2, 5)]
    engine = init_custom(selection)
    src = np.load(source)
    keys = transform_all(src["board"])
    g = np.tile(np.arange(4), len(src["board"]))
    base = src["x"].reshape(-1, 6, 7, 2)
    values = []
    for j, mm in enumerate(MAP):
        p = custom_features(
            engine, len(selection), np.repeat(keys[j], 4), G_SWAP[g] if j % 2 else g
        )
        values.append(p[:, mm][:, :, [0] + list(mm + 1)])
    v = np.stack(values)
    # Sixteen separate values preserve individual factor and frame combinations
    # while per-factor symmetric means, repeated over four frames, add a summary.
    original = np.concatenate([t for t in v], axis=-1)
    means = np.tile(v.sum(0, dtype="u2").astype("u1"), (1, 1, 1, 4))
    joined = np.concatenate((original, means, base), -1)
    joined[base[..., 0] == 255] = 255
    dest.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        dest,
        x=joined,
        board=src["board"],
        y=src["y"].reshape(-1, 6),
        d=src["d"].reshape(-1),
    )
    print(dest, dest.stat().st_size, flush=True)


if __name__ == "__main__":
    go(Path(sys.argv[1]), Path(sys.argv[2]))
