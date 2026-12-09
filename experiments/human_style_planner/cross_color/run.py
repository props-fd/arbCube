"""Transfer a first-turn F2L intent recognizer from natural U/D to F/B/L/R cross solves."""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from torch import nn
from torch.nn import functional as F


HERE = Path(__file__).resolve().parent


def prepare(a):
    raw = dict(np.load(a.choices))
    data = dict(np.load(a.actions))
    pre = np.flatnonzero(raw["observed"] == 0)
    early = np.flatnonzero(raw["observed"] == 2)

    def key(d, i):
        return str(d["id"][i]), int(d["stage"][i])

    index = {key(raw, i): i for i in pre}
    matches = np.array([index[key(raw, i)] for i in early])
    assert np.array_equal(matches, pre)
    assert np.all(raw["label"][matches] == raw["label"][early])
    by_id = dict(zip(raw["id"][pre], raw["cross"][pre]))
    color = np.array([by_id[k] for k in data["id"]])
    source = np.isin(color, list("UD"))
    is_ud = np.isin(raw["cross"][matches], list("UD"))
    train = np.flatnonzero((data["split"] == 0) & source)
    rows = {}
    for kind, split, region in [
        ("train", 0, True),
        ("val", 1, True),
        ("source", 2, True),
        ("transfer", 2, False),
    ]:
        rows[kind] = np.flatnonzero(
            (raw["split"][matches] == split) & (is_ud == region)
        )
    from features import macro_graph, observed_features

    graph = macro_graph()
    track = np.load(a.tracks)[matches]
    features = raw["features"][matches]
    mask = raw["available"][matches]
    obs, _ = observed_features(track, features, mask, graph)
    c, e = track // 24, track % 24
    x = np.concatenate(
        [features, track, c, e, obs]
        + [
            np.eye(24, dtype=np.uint8)[piece].reshape(len(track), 4, -1)
            for piece in [c, e]
        ],
        -1,
    ).astype(np.float32)
    lookup = {
        (str(id_), int(stage), int(slot)): i
        for i, (id_, stage, slot, step, split) in enumerate(
            zip(data["id"], data["stage"], data["slot"], data["step"], data["split"])
        )
        if step == 0 and split != 0
    }
    asks = {
        s: np.array(
            [[lookup[(*key(raw, matches[i]), j)] for j in range(4)] for i in rows[s]]
        )
        for s in ["val", "source", "transfer"]
    }
    labels = raw["label"][matches]
    audit = {
        s: dict(
            n=len(ix),
            athletes=len(np.unique(raw["athlete"][matches][ix])),
            solves=len(np.unique(raw["id"][matches][ix])),
            crosses={
                str(v): int((raw["cross"][matches][ix] == v).sum())
                for v in np.unique(raw["cross"][matches][ix])
            },
            choices={
                str(v): int((mask[ix].sum(1) == v).sum())
                for v in np.unique(mask[ix].sum(1))
            },
        )
        for s, ix in rows.items()
    }
    audit["training_actions"] = len(train)
    assert all(
        not set(raw["athlete"][matches][rows["train"]])
        & set(raw["athlete"][matches][rows[s]])
        and not set(raw["key"][matches][rows["train"]])
        & set(raw["key"][matches][rows[s]])
        for s in ["val", "source", "transfer"]
    )
    write(a.out / "data.json", audit)
    return data, x, mask, labels, rows, asks, train, graph


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def fit_classic(a, data, x, mask, y, rows, asks, train):
    from classical import scores
    from action_tree import features as action_features
    from empirical import grouping

    t, v = rows["train"], rows["val"]
    val_truth = y[v]
    target = np.arange(4) == y[:, None]
    best = 10
    hist = []
    for leaves in [15, 31]:
        model = HistGradientBoostingClassifier(
            max_leaf_nodes=leaves,
            learning_rate=0.1,
            l2_regularization=2,
            min_samples_leaf=25,
            early_stopping=False,
            random_state=224,
            warm_start=True,
        )
        for n in [100, 220]:
            model.set_params(max_iter=n)
            model.fit(x[t][mask[t]], target[t][mask[t]])
            p = scores(model, x[v], mask[v])
            score = -np.log(p[np.arange(len(v)), val_truth]).mean()
            hist.append([leaves, n, score])
            if score < best:
                best = score
                joblib.dump(model, a.out / "prior.joblib", compress=3)
    clf = joblib.load(a.out / "prior.joblib")
    for s in asks:
        np.save(
            a.out / f"prior_{s}.npy",
            np.log(np.maximum(scores(clf, x[rows[s]], mask[rows[s]]), 1.0e-12)),
        )
    write(a.out / "prior.json", hist)
    for alpha in [1, 3, 10, 30, 100]:
        p = np.full((len(data["target"]), 18), 1 / 18.0)
        for raw in grouping(data):
            _, ix = np.unique(raw, return_inverse=True)
            n = np.zeros((ix.max() + 1, 18))
            np.add.at(n, (ix[train], data["target"][train]), 1)
            c = n[ix]
            p = (c + alpha * p) / (c.sum(1, keepdims=True) + alpha)
        for s, ix in asks.items():
            np.save(
                a.out / f"counts_{alpha}_{s}.npy", np.log(p[ix, data["target"][ix]])
            )
    ax = action_features(data["state"], data["grip"], data["slot"])
    z = asks["val"][np.arange(len(v)), val_truth]
    valid = []
    for leaves in [15, 31]:
        tree = HistGradientBoostingClassifier(
            max_leaf_nodes=leaves,
            max_iter=65,
            min_samples_leaf=25,
            l2_regularization=2,
            learning_rate=0.1,
            early_stopping=False,
            random_state=224,
        ).fit(ax[train], data["target"][train])
        assert np.array_equal(tree.classes_, np.arange(18))
        for s, ix in asks.items():
            w = ix.ravel()
            lp = np.log(
                np.maximum(
                    tree.predict_proba(ax[w])[np.arange(len(w)), data["target"][w]],
                    1e-12,
                )
            )
            np.save(a.out / f"actiontree_{leaves}_{s}.npy", lp.reshape(ix.shape))
        valid.append(
            float(
                -np.log(
                    tree.predict_proba(ax[z])[np.arange(len(z)), data["target"][z]]
                ).mean()
            )
        )
        if valid[-1] == min(valid):
            joblib.dump(tree, a.out / "actiontree.joblib", compress=3)
    write(a.out / "actiontree.json", valid)


def fit_net(a, data, y, rows, asks, train, graph):
    from goal_policy import GoalPolicy

    dev = torch.device(a.device)
    torch.set_num_threads(2)
    inputs = [
        torch.tensor(data[k], dtype=torch.long, device=dev)
        for k in ["state", "grip", "slot"]
    ]
    labels = torch.tensor(data["target"], dtype=torch.long, device=dev)
    for family in a.arms:
        for width, drop in [(16, 0.06), (28, 0.22)]:
            for seed in a.seeds:
                name = f"{family}_{width}_{seed}"
                if (a.out / (name + ".json")).exists():
                    continue
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                net = GoalPolicy(family, width, drop, graph).to(dev)
                opt = torch.optim.AdamW(net.parameters(), lr=0.0017, weight_decay=0.015)
                best = 1e9
                curve = []

                def logp(indices):
                    out = []
                    for sl in np.array_split(
                        indices.ravel(), max(1, int(np.ceil(indices.size / 768)))
                    ):
                        q = net(*(z[sl] for z in inputs)).log_softmax(1)
                        out.append(
                            q[torch.arange(len(sl), device=dev), labels[sl]]
                            .cpu()
                            .numpy()
                        )
                    return np.concatenate(out).reshape(indices.shape)

                for ep in range(a.epochs):
                    net.train()
                    for ix in np.array_split(
                        rng.permutation(train), max(1, len(train) // 512)
                    ):
                        opt.zero_grad(set_to_none=True)
                        loss = F.cross_entropy(
                            net(*(z[ix] for z in inputs)), labels[ix]
                        )
                        loss.backward()
                        nn.utils.clip_grad_norm_(net.parameters(), 3)
                        opt.step()
                    if ep in [4, 7]:
                        opt.param_groups[0]["lr"] *= 0.55
                    net.eval()
                    with torch.inference_mode():
                        valid = logp(
                            asks["val"][np.arange(len(rows["val"])), y[rows["val"]]]
                        )
                        nll = float(-valid.mean())
                        curve.append(nll)
                        if nll < best:
                            best = nll
                            torch.save(
                                dict(
                                    family=family,
                                    width=width,
                                    drop=drop,
                                    weights={
                                        k: v.detach().cpu()
                                        for k, v in net.state_dict().items()
                                    },
                                ),
                                a.out / f"{name}.pt",
                            )
                ck = torch.load(
                    a.out / f"{name}.pt", weights_only=True, map_location=dev
                )
                net.load_state_dict(ck["weights"])
                with torch.inference_mode():
                    for s, ix in asks.items():
                        np.save(a.out / f"{name}_{s}.npy", logp(ix))
                write(
                    a.out / f"{name}.json",
                    dict(
                        seed=seed,
                        device=str(dev),
                        epochs=a.epochs,
                        nll_curve=curve,
                        parameters=sum(
                            p.numel() for p in net.parameters() if p.grad is not None
                        ),
                    ),
                )
                print(name, best, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=HERE.parent)
    for k in ["choices", "actions", "tracks"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--mode", choices=["base", "net"], required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    p.add_argument("--arms", nargs="+", default=["graph", "shared", "flat", "rewired"])
    p.add_argument("--seeds", nargs="+", type=int, default=[51, 224])
    p.add_argument("--epochs", type=int, default=10)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    sys.path.insert(0, str(a.project / "intent_graph"))
    d, x, mask, y, rows, asks, t, g = prepare(a)
    if a.mode == "base":
        with threadpool_limits(limits=2):
            fit_classic(a, d, x, mask, y, rows, asks, t)
    else:
        fit_net(a, d, y, rows, asks, t, g)


if __name__ == "__main__":
    main()
