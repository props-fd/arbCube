"""Evaluate the trained goal-conditioned 18-way policies at observed stage prefixes."""

import argparse
import json
import joblib
import numpy as np
import torch
from goal_policy import GoalPolicy, join
from features import HERE, macro_graph
from evaluate import cluster
from action_tree import features as tree_inputs
from empirical import grouping


def main(a):
    d = np.load(a.actions)
    raw = np.load(a.data)
    t0 = raw["split"] == 2
    keep = t0 & (raw["observed"] == 2)
    labels = raw["label"][keep]
    athletes = raw["athlete"][keep]
    refs = [join(raw, d, k, 2) for k in [0, 1]]
    choice = np.concatenate([q[np.arange(len(q)), labels] for q in refs])
    group = np.tile(athletes, 2)
    classified = d["target"][choice]
    inp = [
        torch.tensor(d[k][choice], dtype=torch.long) for k in ("state", "grip", "slot")
    ]
    graph = macro_graph()
    models = {}
    for arm in ("graph", "shared", "flat", "rewired"):
        post = []
        for file in sorted(a.out.glob(f"action_{arm}_*.pt")):
            ck = torch.load(file, map_location="cpu", weights_only=True)
            net = GoalPolicy(arm, 20, 0.12, graph)
            net.load_state_dict(ck["weights"])
            net.eval()
            with torch.inference_mode():
                post.append(
                    torch.cat(
                        [
                            net(*(v[b] for v in inp)).softmax(1)
                            for b in np.array_split(np.arange(len(choice)), 24)
                        ]
                    ).numpy()
                )
        models[arm] = np.mean(post, axis=0)
    clf = joblib.load(a.out / "action_tree.joblib")
    models["boosted"] = clf.predict_proba(tree_inputs(*(t.numpy() for t in inp)))
    alpha = json.loads((a.out / "action_counts.json").read_text())["smoothing"]
    train = d["split"] == 0
    p = np.full((len(train), 18), 1 / 18.0)
    for raw_key in grouping(d):
        _, ix = np.unique(raw_key, return_inverse=True)
        n = np.zeros((ix.max() + 1, 18))
        np.add.at(n, (ix[train], d["target"][train]), 1)
        c = n[ix]
        p = (c + alpha * p) / (c.sum(1, keepdims=True) + alpha)
    models["counts"] = p[choice]
    correct = {
        name: (p.argmax(1) == classified).astype(float) for name, p in models.items()
    }
    res = {
        "cases": len(choice),
        "athletes": len(set(group)),
        "accuracy": {k: float(y.mean()) for k, y in correct.items()},
        "log_loss": {
            k: float(-np.log(p[np.arange(len(p)), classified].clip(1e-12)).mean())
            for k, p in models.items()
        },
        "graph_minus": {
            k: cluster(correct["graph"] - y, group) for k, y in correct.items()
        },
    }
    (a.out / "action_accuracy.json").write_text(json.dumps(res, indent=2) + "\n")
    print(res["accuracy"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--actions", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", type=type(HERE), default=HERE / "results")
    from threadpoolctl import threadpool_limits

    torch.set_num_threads(2)
    with threadpool_limits(limits=2):
        main(p.parse_args())
