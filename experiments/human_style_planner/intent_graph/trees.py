"""Candidate-wise histogram gradient boosting with the same geometry and causal history."""

import argparse
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from features import HERE, macro_graph, observed_features
from classical import scores


def run(args):
    data = np.load(args.data)
    tracks = np.load(args.tracks)
    raw, available, labels = data["features"], data["available"], data["label"]
    graph = macro_graph()
    obs, _ = observed_features(tracks, raw, available, graph)
    # Expose raw and one-hot representations of each separate piece position, like the neural controls.
    c, e = tracks // 24, tracks % 24
    x = np.concatenate(
        [np.eye(24, dtype=np.uint8)[a].reshape(len(raw), 4, -1) for a in [c, e]]
        + [raw, tracks, c, e, obs],
        -1,
    ).astype("float32")
    train, valid, test = [data["split"] == k for k in range(3)]
    targets = np.arange(4)[None, :] == labels[:, None]
    best = np.inf
    score_grid = []
    for leaves in (15, 31):
        clf = HistGradientBoostingClassifier(
            max_leaf_nodes=leaves,
            max_iter=120,
            min_samples_leaf=28,
            l2_regularization=2.0,
            learning_rate=0.12,
            early_stopping=False,
            random_state=224,
            warm_start=True,
        )
        for steps in (120, 260):
            clf.set_params(max_iter=steps)
            clf.fit(x[train][available[train]], targets[train][available[train]])
            p = scores(clf, x[valid], available[valid])
            val = float(-np.log(p[np.arange(len(p)), labels[valid]]).mean())
            score_grid.append([leaves, steps, val])
            if val < best:
                best = val
                choice = (leaves, steps)
                joblib.dump(clf, args.out / "tree.joblib", compress=3)
                np.save(args.out / "tree_val.npy", p)
    clf = joblib.load(args.out / "tree.joblib")
    np.save(args.out / "tree_test.npy", scores(clf, x[test], available[test]))
    (args.out / "tree.json").write_text(
        json.dumps(dict(val_grid=score_grid, selected=choice), indent=2) + "\n"
    )
    print("tree", choice, best, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    with threadpool_limits(limits=2):
        run(p.parse_args())
