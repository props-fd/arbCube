"""Calibrate extended-cross move and distance evidence with two-ply lookahead."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "cross_transfer"))
from engine import build, from_moves, features, TRANS
from prepare import label
from evaluate import lookup, success

MODES = ["tuned_pdb", "flat_mlp", "shared_mlp", "typed_graph", "typed_rewired"]


def large(cache, lib):
    forbidden = set()
    for split in ["train", "validation", "official"]:
        forbidden.update(s.tobytes() for s in np.load(cache / f"{split}.npz")["s"])
    states = []
    rows = []
    for line in (HERE.parent / "data/wca_pretraining.jsonl").read_text().splitlines():
        row = json.loads(line)
        s = from_moves(row["scramble_moves"])
        if s.tobytes() not in forbidden:
            states.append(s)
            rows.append(row)
            forbidden.add(s.tobytes())
    return label(lib, states), rows


def all_features(lib, states, model, neighborhood=None):
    # A common expansion produces 18 child states; each also exposes all 18 successors.
    result = []
    for st in np.array_split(states, (len(states) + 95) // 96):
        root = features(lib, st) if neighborhood is None else neighborhood[0]
        child = TRANS[
            np.arange(6)[None, None, :], np.arange(18)[None, :, None], st[:, None, :]
        ]
        x = (
            features(lib, child.reshape(-1, 6))
            if neighborhood is None
            else neighborhood[1]
        )
        q = model(x).astype(np.float32).reshape(len(st), 18, 18)
        parent = model(root).astype(np.float32)
        # Consecutive turns of the same face cannot belong to a shortest sequence.
        q[:, np.arange(18) // 3 == np.arange(18)[:, None] // 3] = -np.inf
        ordered = np.sort(q, axis=-1)
        # Summary features are invariant to extending a learned score by an
        # overall fixed constant. They retain the strongest available next
        # move and the density of near-optimal continuations.
        best = ordered[:, :, -1]
        norm = logsumexp(q, axis=-1)
        ent = norm - np.sum(
            softmax(q, axis=-1) * np.where(np.isfinite(q), q, 0), axis=-1
        )
        c = x[:, 18].reshape(len(st), 18, 15)
        distance = c.max(-1)
        wins = (distance == 0).astype(float)
        result.append(
            np.stack(
                [
                    parent,
                    best,
                    ordered[:, :, -2],
                    ordered[:, :, -4],
                    norm,
                    ent,
                    -distance.astype(float),
                    -c.mean(-1),
                    wins,
                ],
                axis=-1,
            ).astype(np.float32)
        )
    return np.concatenate(result)


def fit_weights(x, y, regularization):
    # Fit one move-shared linear readout to exactly the same statistics per method.
    g = x - x.mean(axis=1, keepdims=True)
    scale = np.sqrt((g * g).mean((0, 1))).clip(0.01)
    g = np.asarray(g / scale, np.float64)
    target = y / y.sum(1, keepdims=True)

    def objective(w):
        z = g @ w
        logits = z - logsumexp(z, axis=1, keepdims=True)
        loss = -(target * logits).sum(1).mean() + 0.5 * regularization * np.sum(w * w)
        grad = ((np.exp(logits) - target)[:, :, None] * g).sum(1).mean(
            0
        ) + regularization * w
        return loss, grad

    opt = minimize(
        objective,
        np.zeros(x.shape[-1]),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 150},
    )
    return opt.x / scale


def interval(delta, competition_idx):
    rng = np.random.default_rng(94523)
    sizes = np.bincount(competition_idx)
    sums = np.bincount(competition_idx, weights=delta)
    vals = []
    for i in range(12):
        inds = rng.integers(len(sizes), size=(250, len(sizes)))
        vals.extend(sums[inds].sum(1) / sizes[inds].sum(1))
    return {
        "delta": float(np.mean(delta)),
        "ci": np.quantile(vals, [0.025, 0.975]).tolist(),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--modes", nargs="+", default=MODES)
    p.add_argument("--cpu-threads", default=3, type=int)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(a.cpu_threads)
    old = HERE.parent / "cross_transfer/results"
    lib = build()
    v = np.load(a.cache / "validation.npz")
    validation = v["s"]
    y = v["y"]
    # Split old validation into calibration and selection, keeping official scrambles untouched.
    perm = np.random.default_rng(493).permutation(len(y))
    fit = perm[:2700]
    select = perm[2700:]
    t, rows = large(a.cache, lib)
    order = np.unique([r["competition_id"] for r in rows], return_inverse=True)[1]
    all_results = {}
    predictions = {}
    aggregate = {}
    for name in a.modes:
        print("scoring", name, flush=True)
        weight = (
            json.loads((old / "summary.json").read_text())[
                "chosen_classical_tie_weight"
            ]
            if name == "tuned_pdb"
            else torch.load(old / f"{name}.pt", map_location="cpu", weights_only=True)
        )
        model = lookup(weight)
        fv = all_features(lib, validation, model)
        ft = all_features(lib, t["s"], model)
        # Select using the held-out calibration subset only. Include a no-lookahead candidate.
        trials = [(None, np.eye(fv.shape[-1])[0])]
        trials += [
            (r, fit_weights(fv[fit], y[fit], r))
            for r in [0.0001, 0.001, 0.01, 0.05, 0.2]
        ]

        def crossent(w):
            z = fv[select] @ w
            return float(
                np.mean(
                    -np.sum(
                        (y[select] / y[select].sum(1, keepdims=True))
                        * (z - logsumexp(z, axis=1, keepdims=True)),
                        axis=1,
                    )
                )
            )

        best = min(trials, key=lambda rw: crossent(rw[1]))
        # Refit the chosen weight penalty on full validation after locking the hyperparameter.
        weights = fit_weights(fv, y, best[0]) if best[0] is not None else best[1]
        score = ft @ weights
        one = success(ft[:, :, 0], t["y"])
        hit = success(score, t["y"])
        predictions[name] = hit
        predictions[name + "_one_ply"] = one
        aggregate[name] = {
            "one_ply": float(one.mean()),
            "lookahead": float(hit.mean()),
            "hard_lookahead": float(hit[t["d"] >= 8].mean()),
            "vs_one_ply": interval(hit.astype(int) - one.astype(int), order),
            "weights": weights.tolist(),
            "penalty": best[0],
            "validation_losses": [
                {"penalty": r, "loss": crossent(w)} for r, w in trials
            ],
        }
        print(
            name,
            aggregate[name]["lookahead"],
            aggregate[name]["vs_one_ply"],
            flush=True,
        )
    comparisons = (
        {
            k: interval(predictions["typed_graph"].astype(int) - v.astype(int), order)
            for k, v in predictions.items()
            if k != "typed_graph"
        }
        if "typed_graph" in predictions
        else {}
    )
    summary = {
        "n": len(rows),
        "competitions": int(order.max() + 1),
        "calibration_fit": len(fit),
        "calibration_select": len(select),
        "models": aggregate,
        "typed_graph_minus": comparisons,
    }
    (a.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (a.out / "per_start.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["id", "competition", "distance", *predictions])
        for i, r in enumerate(rows):
            w.writerow(
                [
                    r["id"],
                    r["competition_id"],
                    t["d"][i],
                    *[int(v[i]) for v in predictions.values()],
                ]
            )


if __name__ == "__main__":
    main()
