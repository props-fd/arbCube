"""A memory-matched selection of four/five-piece tables under graph and cube symmetries."""

from pathlib import Path
import sys
import json
import numpy as np
from transforms import MAP, G_SWAP, transform_all
from mixed import init_custom, custom_features
from baseline import measure, hand


def evaluate(src, evalsets, selection):
    engine = init_custom(selection)
    layouts = []
    for panel in evalsets:
        z = np.load(panel)
        b = np.repeat(z["board"], 4)
        g = np.tile(np.arange(4), len(z["board"]))
        base = z["x"].reshape(-1, 6, 7, 2)
        views = []
        for i, (k, mm) in enumerate(zip(transform_all(b), MAP)):
            v = custom_features(engine, len(selection), k, G_SWAP[g] if i % 2 else g)
            views.append(v[:, mm][:, :, [0] + list(mm + 1)])
        a = np.concatenate(views + [base], -1)
        a[base[..., 0] == 255] = 255
        layouts.append((a.astype("f4"), z["y"].reshape(-1, 6)))

    def tune():
        scores = []
        for w in (0.0, 0.1, 0.3, 0.65, 1.0):
            for gam in (0.5, 1.0, 1.5):
                for beta in (0.0, 0.15, 0.5):
                    par = (w, gam, beta)
                    n = measure(hand(layouts[0][0], par), layouts[0][1])
                    f = measure(hand(layouts[1][0], par), layouts[1][1])
                    scores.append(((n + 2 * f) / 3, par))
        return max(scores, key=lambda t: t[0])[1]

    p = tune()
    stats = {"params": p, "selection": selection}
    for i, (x, y) in enumerate(layouts):
        pred = hand(x, p)
        name = ["near_val", "far_val", "near_test", "far_test"][i]
        stats[name] = measure(pred, y)
        if i >= 2:
            np.save("classical/sym5_" + name + ".npy", pred.astype("f4"))
    Path("classical/sym5.json").write_text(json.dumps(stats, indent=2))
    print(stats, flush=True)


if __name__ == "__main__":
    drill = Path(sys.argv[1])
    deep = Path(sys.argv[2])
    evaluate(
        None,
        [
            drill / "dataset/validation.npz",
            deep / "hard_val.npz",
            drill / "dataset/test.npz",
            deep / "hard_panel.npz",
        ],
        [(2, 5), (2, 14), (5, 0), (5, 13), (5, 6)],
    )
