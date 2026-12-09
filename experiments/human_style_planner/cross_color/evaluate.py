"""Validation-selected first-turn fusion and paired athlete bootstrap on natural transfer."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.special import log_softmax


def metric(z, y):
    return dict(
        accuracy=float(np.mean(z.argmax(1) == y)),
        nll=float(-z[np.arange(len(z)), y].mean()),
    )


def main(a):
    d = dict(np.load(a.choices))
    boundary = d["observed"] == 0
    ud = np.isin(d["cross"], list("UD"))
    ix = dict(
        val=np.flatnonzero(boundary & ud & (d["split"] == 1)),
        source=np.flatnonzero(boundary & ud & (d["split"] == 2)),
        transfer=np.flatnonzero(boundary & ~ud & (d["split"] == 2)),
    )
    parts = {}
    for s, r in ix.items():
        parts[s] = dict(
            y=d["label"][r],
            mask=d["available"][r],
            athlete=d["athlete"][r],
            cross=d["cross"][r],
            id=d["id"][r],
            stage=d["stage"][r],
        )
    pri = {s: np.load(a.out / f"prior_{s}.npy") for s in parts}
    opts = dict(
        counts=[[f"counts_{i}"] for i in [1, 3, 10, 30, 100]],
        boosted=[[f"actiontree_{i}"] for i in [15, 31]],
    )
    for family in ["graph", "flat", "shared", "rewired"]:
        completed = [
            [f"{family}_{width}_{seed}" for seed in a.seeds]
            for width in [16, 28]
            if all(
                (a.out / f"{family}_{width}_{seed}_transfer.npy").exists()
                for seed in a.seeds
            )
        ]
        if completed:
            opts[family] = completed
    preds = {s: {} for s in parts}
    summary = {
        "set_sizes": {s: len(r) for s, r in ix.items()},
        "selected": {},
        "results": {},
    }

    def mix(p, lp, scale, beta, mask):
        return log_softmax(np.where(mask, scale * p + beta * lp, -1.0e9), axis=1)

    scales = [0.5, 0.75, 1, 1.25, 1.5, 2]
    betas = [0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 2]

    def ensemble(names, s):
        return np.logaddexp.reduce(
            np.stack([np.load(a.out / f"{n}_{s}.npy") for n in names]), 0
        ) - np.log(len(names))

    opts["prior"] = [[]]
    for family, settings in opts.items():
        vals = []
        for names in settings:
            lp = ensemble(names, "val") if names else np.zeros_like(pri["val"])
            for b in betas if names else [0.0]:
                for scale in scales:
                    z = mix(pri["val"], lp, scale, b, parts["val"]["mask"])
                    vals.append((metric(z, parts["val"]["y"])["nll"], scale, b, names))
        loss, scale, b, names = min(vals)
        if family in ("graph", "shared", "flat", "rewired"):
            ablation = []
            for setting in settings:
                local_loss, local_scale, local_beta, _ = min(
                    v for v in vals if v[3] == setting
                )
                transferred = mix(
                    pri["transfer"],
                    ensemble(setting, "transfer"),
                    local_scale,
                    local_beta,
                    parts["transfer"]["mask"],
                )
                ablation.append(
                    dict(
                        members=setting,
                        source_validation_nll=local_loss,
                        **metric(transferred, parts["transfer"]["y"]),
                    )
                )
            summary.setdefault("architecture_grid", {})[family] = ablation
        summary["selected"][family] = dict(
            names=names, prior_scale=scale, action_scale=b, validation_nll=loss
        )
        for s, info in parts.items():
            lp = ensemble(names, s) if names else np.zeros_like(pri[s])
            preds[s][family] = mix(pri[s], lp, scale, b, info["mask"])
    if (a.out / "directtree_transfer.npy").exists():
        for s in parts:
            preds[s]["direct_tree"] = np.load(a.out / f"directtree_{s}.npy")
    if all(k in preds["val"] for k in ["direct_tree", "boosted"]):
        trials = []
        for weight in np.linspace(0, 1, 21):
            combined = log_softmax(
                weight * preds["val"]["direct_tree"]
                + (1 - weight) * preds["val"]["boosted"],
                axis=1,
            )
            trials.append((metric(combined, parts["val"]["y"])["nll"], weight))
        loss, weight = min(trials)
        summary["selected"]["classical_ensemble"] = dict(
            direct_weight=float(weight), validation_nll=loss
        )
        for s in parts:
            preds[s]["classical_ensemble"] = log_softmax(
                weight * preds[s]["direct_tree"] + (1 - weight) * preds[s]["boosted"],
                axis=1,
            )
    scores = {}
    for s, info in parts.items():
        yy = info["y"]
        models = preds[s]
        res = {m: metric(z, yy) for m, z in models.items()}
        _, inv = np.unique(info["athlete"], return_inverse=True)
        if "graph" in models:
            ng = inv.max() + 1
            weights = np.bincount(inv)
            boot = np.random.default_rng(66).integers(ng, size=(12500, ng))
            den = weights[boot].sum(1)
            res["graph_minus"] = {}
            for m, z in models.items():
                if m == "graph":
                    continue
                deltas = {
                    "accuracy": (models["graph"].argmax(1) == yy).astype(int)
                    - (z.argmax(1) == yy),
                    "nll": z[np.arange(len(yy)), yy]
                    - models["graph"][np.arange(len(yy)), yy],
                }
                pair = {}
                for k, dt in deltas.items():
                    sums = np.bincount(inv, weights=dt)
                    interval = np.quantile(sums[boot].sum(1) / den, [0.025, 0.975])
                    pair[k] = [float(dt.mean()), *map(float, interval)]
                res["graph_minus"][m] = pair
        res["by_cross"] = {}
        for cross in np.unique(info["cross"]):
            sel = info["cross"] == cross
            res["by_cross"][str(cross)] = {
                m: metric(z[sel], yy[sel]) for m, z in models.items()
            }
        res["by_available_count"] = {}
        for n in [2, 3, 4]:
            sel = info["mask"].sum(1) == n
            res["by_available_count"][str(n)] = {
                m: metric(z[sel], yy[sel]) for m, z in models.items()
            }
        size = np.bincount(inv)
        dominant = int(size.argmax())
        remainder = inv != dominant
        res["athlete_sensitivity"] = {
            "largest_count": int(size[dominant]),
            "other_count": int(remainder.sum()),
            "other_athletes": {
                m: metric(z[remainder], yy[remainder]) for m, z in models.items()
            },
            "macro_accuracy": {
                m: float((np.bincount(inv, weights=z.argmax(1) == yy) / size).mean())
                for m, z in models.items()
            },
        }
        scores[s] = res
        np.savez_compressed(a.out / f"predictions_{s}.npz", **info, **models)
    summary["results"] = scores
    if "graph" in opts:
        individual = {}
        for family in ["graph", "rewired", "shared", "flat"]:
            if family not in summary["selected"]:
                continue
            log = summary["selected"][family]
            for name in log["names"]:
                info = parts["transfer"]
                z = mix(
                    pri["transfer"],
                    ensemble([name], "transfer"),
                    log["prior_scale"],
                    log["action_scale"],
                    info["mask"],
                )
                individual[name] = metric(z, info["y"])
        summary["individual_seeds_at_ensemble_settings"] = individual
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(
        {
            k: v
            for k, v in scores["transfer"].items()
            if k not in ["graph_minus", "by_cross", "by_available_count"]
        }
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--choices", type=Path, required=True)
    p.add_argument(
        "--out", type=Path, default=Path(__file__).resolve().parent / "results"
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[51, 224])
    main(p.parse_args())
