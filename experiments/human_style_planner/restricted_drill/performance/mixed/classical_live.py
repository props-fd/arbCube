"""Initialize and score one classical configuration per process; all lookup tables derive from cube moves."""

import json
from pathlib import Path
import numpy as np
from joblib import load
from baseline import hand
from boost2 import features as boost_features
from mixed import init_custom, custom_features

HERE = Path(__file__).resolve().parent


def init_policy(kind="compact", results=HERE / "classical"):
    if kind == "symmetry":
        from symmetry_policy import init_policy as symmetry

        return symmetry(classical=True)
    selection = [(2, p) for p in range(16)]
    q = (0.65, 1.5, 0.0)
    if kind == "reallocated":
        config = json.loads((results / "memory.json").read_text())["3"]
        selection = [(2, p) for p in config["ids"][0]] + [
            (5, p) for p in config["ids"][1]
        ]
        q = config["params"]
    if kind == "large":
        selection = [(3, p) for p in range(16)]
        q = (0, 1, 0.1)
    if kind == "boost":
        mdl = load(results / "boost2.joblib")
        blend = json.loads((results / "boost2.json").read_text())["best"]["weight"]
    if kind not in ("compact", "reallocated", "large", "boost"):
        raise ValueError(kind)
    lib = init_custom(selection)

    def score(b, g, base):
        x = custom_features(lib, len(selection), b, g)
        x[base[..., 0] == 255] = 255
        a = np.concatenate((base, x), -1).astype("f4")
        if kind == "boost":
            a = np.concatenate((x, base), -1).astype("f4")
            f, l = boost_features(a)
            p = np.zeros(l.shape)
            p[l] = mdl.decision_function(f[l])
            return np.where(l, p * blend + hand(a, q), -10000)
        return hand(a, q)

    return score


def init_symmetry_ceiling(size=3):
    """Four-frame raw lower bound, selected on weighted original/deep validation panels."""
    from transforms import MAP, G_SWAP, transform_all
    from mixed import init

    if size == 3:
        lib, _ = init(size=3)
        q = (0.1, 1.5, 0.0)
    elif size == "balanced":
        lib = init_custom([(2, 5), (2, 14), (5, 0), (5, 13), (5, 6)])
        q = (1.0, 1.5, 0.15)
    else:
        lib, _ = init(size=2)
        q = (0.1, 1.5, 0.0)

    def predict(b, g, base):
        views = []
        g = np.asarray(g, dtype="u1")
        for i, (key, mm) in enumerate(zip(transform_all(b), MAP)):
            v = lib.compute(key, G_SWAP[g] if i % 2 else g)
            views.append(v[:, mm][:, :, [0] + list(mm + 1)])
        a = np.concatenate(views + [base], -1).astype("f4")
        a[base[..., 0] == 255] = 255
        return hand(a, q)

    return predict
