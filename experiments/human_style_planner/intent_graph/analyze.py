"""Validation-only model selection, action-likelihood calibration, and paired athlete intervals."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize
from features import HERE, ROOT
from evaluate import cluster

KINDS = ("graph", "shared", "flat", "rewired", "lookup")


def calibration(post, labels):
    return float(-np.log(post[np.arange(len(post)), labels].clip(1e-10)).mean())


def pool(files):
    return np.mean([np.load(f) for f in files], 0)


def direct_models(out, lab):
    records = []
    for file in sorted(out.glob("*-*-*.json")):
        trials = json.loads(file.read_text())
        records.append(dict(**trials, name=file.stem))
    scores, selections = {}, {}
    for kind in KINDS:
        options = {}
        for item in records:
            if item["variant"].split(":")[0] != kind:
                continue
            choices = options.setdefault(item["variant"], [])
            choices.append(item["name"])
        # Report a parameter comparison at common seed 51 before averaging the retained multi-seed option.
        value = {
            k: calibration(
                pool([out / (n + "_val.npy") for n in group if n.endswith("-51")]), lab
            )
            for k, group in options.items()
        }
        selected = min(value, key=value.get)
        names = options[selected]
        selections[kind] = dict(variant=selected, validation_grid=value, members=names)
        scores[kind] = {
            k: pool([out / (n + "_" + k + ".npy") for n in names])
            for k in ["val", "test"]
        }
    scores["tree"] = {k: np.load(out / ("tree_" + k + ".npy")) for k in ["val", "test"]}
    return scores, selections


def evaluate(args):
    out = args.out
    d = np.load(args.data)
    split = d["split"]
    valid, test = split == 1, split == 2
    y, obs = d["label"][test], d["observed"][test]
    vobs, vy = d["observed"][valid], d["label"][valid]
    mask = d["available"][test]
    v_mask = d["available"][valid]
    scores, selection = direct_models(out, vy)
    decisions = {k: s["test"] for k, s in scores.items()}
    # A second unsupervised comparator ranks by cross-preserving weighted insertion length.
    from features import macro_graph, observed_features

    tracks = np.load(args.tracks)
    graph = macro_graph()
    _, protected = observed_features(tracks, d["features"], d["available"], graph)
    exact = graph[1][protected[test], tracks[test, :, -1]]
    chosen = mask & (exact == np.where(mask, exact, 100).min(1)[:, None])
    decisions["protected distance"] = chosen / chosen.sum(1, keepdims=True)
    if (out / "residual_selection.json").exists():
        for arm in ["graph", "flat", "shared", "rewired"]:
            decisions["tree residual " + arm] = np.load(
                out / f"residual_{arm}_test.npy"
            )
    old = np.load(ROOT / "pair_intent/results/decisions.npz")
    for k in ("graph", "boosted", "flat", "shared", "distance"):
        decisions["previous " + k] = old[k]
    if not args.direct_only:
        for arm in ["graph", "flat", "shared", "rewired", "tree", "counts"]:
            # Equal priors, likelihood-only, and calibrated combinations use the same physical views.
            path = lambda tag: (
                [out / f"action_{arm}_{tag}.npy"]
                if arm in ("tree", "counts")
                else sorted(out.glob(f"action_{arm}_*_{tag}.npy"))
            )
            like = {
                k: logsumexp(np.stack([np.load(v) for v in path(k)]), axis=0)
                - np.log(len(path(k)))
                for k in ("val", "test")
            }
            alphas = {}
            if arm == "graph" and (out / "residual_selection.json").exists():
                scores["tree residual graph"] = {
                    k: np.load(out / f"residual_graph_{k}.npy") for k in ("val", "test")
                }
            for base in dict.fromkeys(
                [arm if arm != "counts" else "tree", "tree"]
                + (
                    ["tree residual graph"]
                    if arm == "graph" and "tree residual graph" in scores
                    else []
                )
            ):
                validpost = scores[base]["val"][vobs == 2]

                def prob(logits, choice):
                    z = np.where(choice, logits, -1e5)
                    return np.exp(z - logsumexp(z, axis=1, keepdims=True))

                def build(p, lll, a):
                    return a[0] * np.log(p.clip(1e-10)) + (lll * a[None, None, 1:]).sum(
                        2
                    )

                yv = vy[vobs == 2]
                loss = lambda a: (
                    calibration(
                        prob(build(validpost, like["val"], a), v_mask[vobs == 2]), yv
                    )
                    + 0.002 * np.square(a - [1, 0, 0]).sum()
                )
                fit = minimize(
                    loss, [1.0, 0.0, 0.0], method="L-BFGS-B", bounds=[(0.0, 3.0)] * 3
                )
                pred = scores[base]["test"].copy()
                pred[obs == 2] = prob(
                    build(pred[obs == 2], like["test"], fit.x), mask[obs == 2]
                )
                key = f"{base} + {arm} action likelihood"
                decisions[key] = pred
                alphas[base] = dict(
                    weights=fit.x.tolist(), validation_loss=float(fit.fun)
                )
            selection.setdefault(arm, {})["inverse_action_weights"] = alphas
    reports = {}
    for k in [0, 2]:
        sel = obs == k
        actors = d["athlete"][test][sel]
        hit = {
            name: (p[sel].argmax(1) == y[sel]).astype(float)
            if name not in ("protected distance", "previous distance")
            else p[sel][np.arange(sel.sum()), y[sel]]
            for name, p in decisions.items()
        }
        ref = (
            "graph" if k == 0 or args.direct_only else "graph + graph action likelihood"
        )
        reports[k] = dict(
            cases=int(sel.sum()),
            athletes=len(set(actors)),
            accuracy={name: float(v.mean()) for name, v in hit.items()},
            graph_minus={
                name: cluster(hit[ref] - v, actors) for name, v in hit.items()
            },
            log_loss={
                name: calibration(p[sel], y[sel]) for name, p in decisions.items()
            },
        )
    for k in (0, 2):
        selected = obs == k
        people = d["athlete"][test][selected]
        ids, counts = np.unique(people, return_counts=True)
        majority = ids[np.argmax(counts)]
        correct = {
            name: (prob[selected].argmax(1) == y[selected]).astype(float)
            if name not in ("protected distance", "previous distance")
            else prob[selected][np.arange(selected.sum()), y[selected]]
            for name, prob in decisions.items()
        }
        reports[k]["without_largest_athlete"] = {
            n: float(x[people != majority].mean()) for n, x in correct.items()
        }
        reports[k]["equal_athlete_weight"] = {
            n: float(np.mean([x[people == p].mean() for p in ids]))
            for n, x in correct.items()
        }
        if "tree residual graph" in correct:
            reports[k]["residual_graph_minus"] = {
                n: cluster(correct["tree residual graph"] - x, people)
                for n, x in correct.items()
                if n
                in (
                    "previous graph",
                    "tree",
                    "tree residual flat",
                    "tree residual shared",
                    "tree residual rewired",
                )
            }
    res = {"retained": selection, "splits": reports}
    p = out / ("direct_summary.json" if args.direct_only else "summary.json")
    p.write_text(json.dumps(res, indent=2) + "\n")
    np.savez_compressed(
        out / ("direct_audit.npz" if args.direct_only else "predictions.npz"),
        **{name: np.argmax(prob, 1) for name, prob in decisions.items()},
        label=y,
        observed=obs,
        athlete=d["athlete"][test],
        id=d["id"][test],
        stage=d["stage"][test],
    )
    for k, r in reports.items():
        print(k, {i: round(v, 4) for i, v in r["accuracy"].items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--tracks", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--direct-only", action="store_true")
    evaluate(p.parse_args())
