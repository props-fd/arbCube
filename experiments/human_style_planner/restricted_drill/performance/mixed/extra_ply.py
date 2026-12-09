"""Back up the same large-table distance estimates through a third legal turn."""

from pathlib import Path
from time import perf_counter
import argparse, json, sys
import ctypes as C
import numpy as np
from mixed import init as build, features
from transforms import MAP, G_SWAP, transform_all
from baseline import measure


class Heuristic:
    def __init__(self, drill):
        sys.path.insert(0, str(drill))
        from prepare import lib, KEY, UINT

        self.ref = lib(drill.parent)
        self.ref.visited_observations.argtypes = [KEY, UINT, C.c_int, UINT]
        self.ref.successors.argtypes = [KEY, C.c_int, KEY]
        self.pdb, _ = build(size=3)

    def sufficient(self, b, g, base):
        mx = base.max(-1)
        sm = base.sum(-1, dtype="u2")
        for i, (keys, m) in enumerate(zip(transform_all(b), MAP)):
            t = features(self.pdb, keys, G_SWAP[g] if i % 2 else g)[:, m][
                :, :, [0] + list(m + 1)
            ]
            mx = np.maximum(mx, t.max(-1))
            sm += t.sum(-1, dtype="u2")
        return np.stack((mx, sm), axis=-1).astype("u2")

    def observations(self, b, g, base):
        n = len(b)
        b = np.ascontiguousarray(b, dtype="u8")
        g = np.ascontiguousarray(g, dtype="u1")
        first = self.sufficient(b, g, base)[:, :, 0].astype("u2")
        nxt = np.empty((n, 6), "u8")
        self.ref.successors(b, n, nxt)
        eg = np.repeat(g, 6)
        xx = np.empty((n * 6, 6, 7, 2), "u1")
        self.ref.visited_observations(nxt.reshape(-1), eg, n * 6, xx)
        values = self.sufficient(nxt.reshape(-1), eg, xx).reshape(n, 6, 6, 7, 2)
        legal_first = base[:, :, 0, 0] != 255
        legal_second = base[:, :, 1:, 0] != 255
        legal_grand = (xx[:, :, :, 0] != 255).reshape(n, 6, 6, 7)
        # Disallow the inverse of both preceding turns in the corresponding directions.
        valid = (
            legal_grand & legal_second[:, :, :, None] & legal_first[:, :, None, None]
        )
        first[~legal_first] = 65535
        values[~valid] = 65535
        return first, values

    def score(self, b, g, base, w=0.1, root_tie=0.15, child_tie=0.15):
        f, v = self.observations(b, g, base)
        return reduce(f, v, w, root_tie, child_tie)


def reduce(f, v, w, r, c):
    # All branches share the same two-ply comparison at their child.
    root = f[..., 0] + w * f[..., 1] / 66
    score = v[..., 0] + w * v[..., 1] / 66
    mid = score[:, :, :, 0]
    leaf = score[:, :, :, 1:].min(-1)
    child = np.maximum(mid, leaf + 1) + c * mid
    return -np.maximum(root, child.min(-1) + 1) - r * root


def obs(engine, path):
    data = np.load(path)
    b = np.repeat(data["board"], 4)
    g = np.tile(np.arange(4), len(data["board"]))
    x = data["x"].reshape(-1, 6, 7, 2)
    first = []
    nextvals = []
    t0 = perf_counter()
    for i in range(0, len(b), 160):
        p, q = engine.observations(b[i : i + 160], g[i : i + 160], x[i : i + 160])
        first.append(p)
        nextvals.append(q)
    return (
        np.concatenate(first),
        np.concatenate(nextvals),
        data["y"].reshape(-1, 6),
        perf_counter() - t0,
    )


def main(drill, deep, out):
    t0 = perf_counter()
    engine = Heuristic(drill)
    setup = perf_counter() - t0
    out.mkdir(exist_ok=True)
    panels = {}
    for name, p in [
        ("near_validation", drill / "dataset/validation.npz"),
        ("far_validation", deep / "hard_val.npz"),
    ]:
        panels[name] = obs(engine, p)
        print(name, panels[name][-1], flush=True)
    grid = []
    for w in (0.0, 0.1, 0.3, 0.65):
        for r in (0.0, 0.1, 0.3):
            for c in (0.0, 0.1, 0.3):
                par = (w, r, c)
                scores = [measure(reduce(*v[:2], *par), v[2]) for v in panels.values()]
                grid.append(((scores[0] + 2 * scores[1]) / 3, par))
    _, params = max(grid, key=lambda t: t[0])
    record = {
        "setup_seconds": setup,
        "weights": params,
        "judged": "weighted validation accuracy near:far 1:2",
        "panels": {},
    }
    for name, p in [
        ("near_test", drill / "dataset/test.npz"),
        ("far_test", deep / "hard_panel.npz"),
        ("confirmation", deep / "confirmation.npz"),
    ]:
        f, v, y, t = obs(engine, p)
        s = reduce(f, v, *params)
        np.save(out / (name + ".npy"), s.astype("f4"))
        k = np.arange(len(y))
        rec = {
            "accuracy": measure(s, y),
            "correct": int(y[k, s.argmax(1)].sum()),
            "decisions": len(y),
            "feature_seconds": t,
        }
        record["panels"][name] = rec
        print(name, rec, flush=True)
    (out / "three_ply.json").write_text(json.dumps(record, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("drill", type=Path)
    p.add_argument("deep", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    main(a.drill, a.deep, a.out)
