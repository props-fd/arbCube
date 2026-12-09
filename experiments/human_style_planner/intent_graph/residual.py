"""Cross-fitted tree priors and trainable neural corrections on the same evidence."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from torch.nn import functional as F

from fit import TriggerChoice, data_arrays
from features import HERE, macro_graph, observed_features
from classical import scores


def tree_input(tracks, features, mask, graph):
    c, e = tracks // 24, tracks % 24
    summary, _ = observed_features(tracks, features, mask, graph)
    return np.concatenate(
        [np.eye(24, dtype=np.uint8)[a].reshape(len(c), 4, -1) for a in [c, e]]
        + [features, tracks, c, e, summary],
        -1,
    ).astype("float32")


def run(a):
    d = np.load(a.data)
    tracks = np.load(a.tracks)
    graph = macro_graph()
    raw, mask, y, group = d["features"], d["available"], d["label"], d["athlete"]
    train, val, test = [np.flatnonzero(d["split"] == i) for i in range(3)]
    if not a.oof.exists():
        full = tree_input(tracks, raw, mask, graph)
        post = np.zeros(mask.shape)
        q = np.arange(4)[None, :] == y[:, None]
        for fit, score in GroupKFold(n_splits=4).split(train, groups=group[train]):
            tr = train[fit]
            ix = train[score]
            clf = HistGradientBoostingClassifier(
                max_leaf_nodes=15,
                max_iter=260,
                min_samples_leaf=28,
                l2_regularization=2.0,
                learning_rate=0.12,
                early_stopping=False,
                random_state=224,
            )
            clf.fit(full[tr][mask[tr]], q[tr][mask[tr]])
            post[ix] = scores(clf, full[ix], mask[ix])
        clf = joblib.load(a.out / "tree.joblib")
        for ix in [val, test]:
            post[ix] = scores(clf, full[ix], mask[ix])
        np.save(a.oof, post)
    post = np.load(a.oof)
    assert np.allclose(post.sum(1), 1.0)
    prior = torch.tensor(np.log(post.clip(1e-10)), dtype=torch.float32)
    arr = data_arrays(tracks, raw, mask, graph)
    target = torch.tensor(y)
    torch.set_num_threads(2)
    methods = {}
    for arm in a.arms:
        val_probs = []
        test_probs = []
        for seed in [51, 224]:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = TriggerChoice(arm, 24, 2, 0.2, arr[1].shape[-1], graph)
            opt = torch.optim.AdamW(net.parameters(), lr=0.0006, weight_decay=0.02)
            best = np.inf
            history = []

            # Force the classical predictor to be an actual model choice if no correction helps.
            def out(ix):
                return prior[ix] + net(*(f[ix] for f in arr))

            def predict(ix):
                return torch.cat([out(b) for b in np.array_split(ix, 8)])

            for ep in range(12):
                net.train()
                for i in np.array_split(rng.permutation(train), 48):
                    opt.zero_grad(set_to_none=True)
                    z = out(i)
                    loss = F.cross_entropy(z, target[i])
                    loss.backward()
                    opt.step()
                if ep == 6:
                    opt.param_groups[0]["lr"] *= 0.5
                net.eval()
                with torch.inference_mode():
                    logits = predict(val)
                    value = float(F.cross_entropy(logits, target[val]))
                    history.append(value)
                    if value < best:
                        best = value
                        epoch = ep + 1
                        torch.save(
                            net.state_dict(), a.out / f"residual_{arm}_{seed}.pt"
                        )
            net.load_state_dict(
                torch.load(a.out / f"residual_{arm}_{seed}.pt", weights_only=True)
            )
            with torch.inference_mode():
                val_probs.append(predict(val).softmax(1).numpy())
                test_probs.append(predict(test).softmax(1).numpy())
            (a.out / f"residual_{arm}_{seed}.json").write_text(
                json.dumps(dict(best_epoch=epoch, curve=history, seed=seed), indent=2)
                + "\n"
            )
        pv, pt = np.mean(val_probs, 0), np.mean(test_probs, 0)
        # Calibrate the strength of the learned correction on validation only.
        grid = np.linspace(0, 1, 11)
        loss = [
            -np.log(((1 - w) * post[val] + w * pv)[np.arange(len(val)), y[val]]).mean()
            for w in grid
        ]
        w = grid[np.argmin(loss)]
        pt = (1 - w) * post[test] + w * pt
        pv = (1 - w) * post[val] + w * pv
        methods[arm] = dict(
            mixture=float(w), nll=float(min(loss)), grid=np.asarray(loss).tolist()
        )
        np.save(a.out / f"residual_{arm}_test.npy", pt)
        np.save(a.out / f"residual_{arm}_val.npy", pv)
        print(arm, round(min(loss), 4), w, flush=True)
    (a.out / "residual_selection.json").write_text(json.dumps(methods, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--tracks", required=True, type=Path)
    p.add_argument("--oof", required=True, type=Path)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--arms", nargs="+", default=["graph", "flat", "shared", "rewired"])
    with threadpool_limits(limits=2):
        run(p.parse_args())
