"""Exact cube-symmetry reuse of fixed pattern tables at unchanged logical table capacity."""

import json, sys
from pathlib import Path
import numpy as np
from baseline import hand, measure
from mixed import features, init

HERE = Path(__file__).resolve().parent


def images(src, drill):
    sys.path.insert(0, str(drill))
    from prepare import transitions

    T, root = transitions(drill.parent)
    inv = np.array([2, 1, 0, 5, 4, 3])
    swap = np.array([3, 4, 5, 0, 1, 2])
    routes = src["routes"][:, 3]
    lens = np.asarray(src["d"][:, 3], dtype=int)
    pieces = np.arange(11)
    shifts = 5 * np.arange(11, dtype="u8")
    parts = []
    for i, mapping in enumerate([np.arange(6), swap, inv, swap[inv]]):
        state = np.tile(root, (len(lens), 1))
        for step in range(lens.max()):
            ids = np.flatnonzero(lens > step)
            act = mapping[inv[routes[ids, lens[ids] - 1 - step]]]
            state[ids] = T[pieces[None, :], act[:, None], state[ids]]
        key = np.sum(state.astype("u8") << shifts, axis=1, dtype="u8")
        if i == 0:
            assert np.array_equal(key, src["board"])
        parts.append(key)
    return parts


def go(drill, folder, out):
    lib, _ = init(size=2)
    inv = np.array([2, 1, 0, 5, 4, 3])
    swap = np.array([3, 4, 5, 0, 1, 2])
    gswap = np.array([0, 2, 1, 3])
    records = {}
    for fold in ("validation", "test"):
        src = np.load(drill / "dataset" / (fold + ".npz"))
        base = src["x"].reshape(-1, 6, 7, 2)
        y = src["y"].reshape(-1, 6)
        g = np.tile(np.arange(4, dtype="u1"), len(src["board"]))
        variants = []
        for i, (key, mapping) in enumerate(
            zip(images(src, drill), [np.arange(6), swap, inv, swap[inv]])
        ):
            f = features(lib, np.repeat(key, 4), gswap[g] if i % 2 else g)
            f = f[:, mapping][:, :, [0] + list(mapping + 1)]
            f[base[..., 0] == 255] = 255
            variants.append(f)
        a = np.concatenate([*variants, base], axis=-1).astype("f4")
        val = []
        if fold == "validation":
            for w in (0.0, 0.1, 0.3, 0.65):
                for gam in (0.5, 1.0, 1.5):
                    for beta in (0.0, 0.15, 0.5):
                        p = (w, gam, beta)
                        val.append((measure(hand(a, p), y), p))
            q = max(val, key=lambda p: p[0])[1]
        scores = hand(a, q)
        records[fold] = measure(scores, y)
        np.save(out / f"symmetry_hand_{fold}.npy", scores.astype("f4"))
    records.update(params=q, unique_table_bytes=725760, pattern_queries=64)
    (out / "symmetry_hand.json").write_text(json.dumps(records, indent=2))
    print(records)


if __name__ == "__main__":
    go(Path(sys.argv[1]), HERE / "data2", HERE / "classical")
