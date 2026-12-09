"""Direct boosted-tree recognition from the actual first action, with a successor-replay check."""

import argparse
from pathlib import Path
import sys
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from run import HERE, prepare, write


def main(a):
    sys.path.insert(0, str(a.project / "intent_graph"))
    from goal_policy import successor_table
    from classical import scores

    d, x, mask, y, rows, asks, train, g = prepare(a)
    raw = dict(np.load(a.choices))
    pre = np.flatnonzero(raw["observed"] == 0)
    early = np.flatnonzero(raw["observed"] == 2)
    index = {(v, int(k)): i for v, k, i in zip(raw["id"][pre], raw["stage"][pre], pre)}
    ref = np.array([index[raw["id"][i], int(raw["stage"][i])] for i in early])
    first = {
        (v, int(k), int(slot)): i
        for i, (v, k, slot, step) in enumerate(
            zip(d["id"], d["stage"], d["slot"], d["step"])
        )
        if step == 0
    }
    known = np.array(
        [first[raw["id"][i], int(raw["stage"][i]), label] for i, label in zip(ref, y)]
    )
    grips = raw["features"][ref, ..., 6:12]
    turn = d["target"][known]
    relative = np.argsort(d["grip"][known], axis=1)[np.arange(len(known)), turn // 3]
    action = (
        3 * np.take_along_axis(grips, relative[:, None, None], 2)[..., 0]
        + turn[:, None] % 3
    )
    before = (
        raw["features"][ref, ..., 0].astype(int) * 24 + raw["features"][ref, ..., 1]
    )
    next_state, dist = successor_table()
    after = next_state[before, action]
    chk = (
        24 * raw["features"][early, ..., 2].astype(int) + raw["features"][early, ..., 3]
    )
    assert np.array_equal(chk, after)
    nex = np.stack(
        [
            action,
            before // 24,
            before % 24,
            after // 24,
            after % 24,
            dist[before],
            dist[after],
            (before // 24) != (after // 24),
            (before % 24) != (after % 24),
        ],
        -1,
    )
    x = np.concatenate(
        [
            x,
            nex,
            np.eye(18, dtype=np.float32)[action],
            np.eye(24, dtype=np.float32)[after // 24],
            np.eye(24, dtype=np.float32)[after % 24],
        ],
        axis=2,
    )
    t, v = rows["train"], rows["val"]
    gt = y[:, None] == np.arange(4)
    best = np.inf
    grid = []
    for leaves in [15, 31]:
        model = HistGradientBoostingClassifier(
            max_leaf_nodes=leaves,
            early_stopping=False,
            min_samples_leaf=25,
            l2_regularization=2,
            learning_rate=0.1,
            random_state=224,
            warm_start=True,
        )
        for n in [100, 220]:
            model.set_params(max_iter=n)
            model.fit(x[t][mask[t]], gt[t][mask[t]])
            p = scores(model, x[v], mask[v])
            loss = -np.log(p[np.arange(len(v)), y[v]]).mean()
            grid.append([leaves, n, loss])
            if loss < best:
                best = loss
                joblib.dump(model, a.out / "directtree.joblib", compress=3)
    model = joblib.load(a.out / "directtree.joblib")
    for s, ix in rows.items():
        if s != "train":
            np.save(
                a.out / f"directtree_{s}.npy",
                np.log(np.maximum(scores(model, x[ix], mask[ix]), 1e-12)),
            )
    write(
        a.out / "directtree.json",
        dict(validation_grid=grid, candidate_states_verified=int(after.size)),
    )
    print(grid)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=HERE.parent)
    p.add_argument("--out", type=Path, default=HERE / "results")
    for k in ["choices", "actions", "tracks"]:
        p.add_argument("--" + k, type=Path, required=True)
    with threadpool_limits(limits=2):
        main(p.parse_args())
