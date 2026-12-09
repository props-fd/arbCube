"""Tune a two-ply boosted value baseline and compare it on the identical greedy-trajectory starts."""

import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from observations import HERE, TRANS, load, observe
from memory_classic import SECOND
from value_observations import tables, state_observations
from trajectories import rollout, cluster


def main(a):
    tabs = tables()
    tree = joblib.load(a.out / "value_tree.joblib")
    lib = load()
    opt = json.loads((a.out / "classical_extra_ply.json").read_text())
    from classical import costs

    def tree_plies(ch):
        s = TRANS[np.arange(6), SECOND[:, :, None], ch[:, :, None, :]]
        allstates = np.concatenate([ch[:, :, None, :], s], 2).reshape(-1, 6)
        x = state_observations(allstates, tabs)
        vv = (x[:, 27:].max(1) + tree.predict(x)).reshape(len(ch), 18, 16)
        return vv[:, :, 0], vv[:, :, 1:].min(-1)

    z = np.load(a.labels / "validation-labels.npz")
    sel = []
    for i in range(0, len(z["s"]), 64):
        s = z["s"][i : i + 64]
        ch = TRANS[np.arange(6), np.arange(18)[:, None], s[:, None, :]]
        sel.append(np.stack(tree_plies(ch), -1))
    sc = np.concatenate(sel)
    y = z["y"]
    ws = [0, 0.05, 0.15, 0.35, 0.7, 1.5]
    w = max(
        ws,
        key=lambda c: y[
            np.arange(len(y)), (sc[:, :, 1] + c * sc[:, :, 0]).argmin(1)
        ].mean(),
    )

    def tree_cost(s, ch):
        first, second = tree_plies(ch)
        return second + w * first

    def classical_cost(s, ch):
        x = observe(lib, ch.reshape(-1, 6))
        f, b = costs(x, opt["weight"])
        score = b + opt["beta"] * f
        return score.reshape(len(s), 18, 18)[:, np.arange(18)[:, None], SECOND].min(-1)

    report = {}
    for split in ["extra", "official"]:
        arc = np.load(a.out / f"backup_trajectory_{split}.npz")
        st = arc["start"]
        d = arc["exact_depth"]
        ind = arc["index"]
        base = (arc["back_v_graph_length"] == d).astype(int)
        _, inv = np.unique(
            np.load(a.labels / "meta.npz")["competitions"][ind]
            if split == "extra"
            else ind,
            return_inverse=True,
        )
        res = {}
        paths = {}
        for name, fn in [
            ("validation_tuned_tree", tree_cost),
            ("three_ply_classical", classical_cost),
        ]:
            fin, p = rollout(
                st, fn, batch=64, horizon=3 if name == "three_ply_classical" else 2
            )
            hits = (fin == d).astype(int)
            res[name] = dict(
                shortest=int(hits.sum()),
                solved16=int((fin >= 0).sum()),
                graph_minus_shortest=cluster(base - hits, inv),
            )
            paths[name] = p
            paths[name + "_length"] = fin
            print(split, name, res[name], flush=True)
        report[split] = res
        np.savez_compressed(
            a.out / f"strong_trajectory_{split}.npz", index=ind, **paths
        )
    (a.out / "strong_trajectory.json").write_text(
        json.dumps(dict(selected_tree_beta=w, panels=report), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    with threadpool_limits(limits=3):
        main(p.parse_args())
