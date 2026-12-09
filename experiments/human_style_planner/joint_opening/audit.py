"""Compare the frozen joint-opening rankers to the earlier turn-only model and resample athletes."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from joint import ROOT, HERE, ARMS, groups, geometry, fitted_scores, compare
from opening_experiment import opening


def audit_direct(out):
    test = groups()["test"]
    weights = json.loads((out / "weights.json").read_text())
    old = json.loads(
        (ROOT / "opening_experiment/validation_selection.json").read_text()
    )
    distance = geometry([r["scramble_moves"] for r in test])
    new = {a: fitted_scores(a, test, distance, weights[a]) for a in ARMS}
    nets = {
        "physical_graph": opening.open_history_policy(
            ROOT / "model/checkpoints/cubie_graph_ensemble.pt"
        ).eval()
    }
    features, _ = opening.features(False, test, nets)
    first = np.asarray([r["first"] for r in test])
    metrics = {}
    individuals = [
        {
            "id": r["id"],
            "athlete": r["athlete"],
            "color": r["color"],
            "first_turn": r["first"],
        }
        for r in test
    ]
    color = np.asarray([r["color"] for r in test])
    known = color >= 0
    for arm, scores in new.items():
        log = (
            torch.as_tensor(scores).flatten(1).log_softmax(1).numpy().reshape(-1, 6, 18)
        )
        marg = np.logaddexp.reduce(log, axis=1)
        joint = log.reshape(-1, 108)
        metrics[arm] = {
            "first_top1": (marg.argmax(1) == first).astype(float),
            "first_nll": -marg[np.arange(len(first)), first],
        }
        for i, row in enumerate(individuals):
            row[arm + "_turn"] = int(marg[i].argmax())
            row[arm + "_first_nll"] = float(metrics[arm]["first_nll"][i])
            row[arm + "_joint_rank"] = (
                int(1 + np.sum(joint[i] > joint[i, 18 * color[i] + first[i]]))
                if known[i]
                else ""
            )
            row[arm + "_joint_nll"] = (
                float(-joint[i, 18 * color[i] + first[i]]) if known[i] else ""
            )
    for label in features:
        log = (
            torch.as_tensor(
                features[label]
                @ np.asarray(old[label]["raw_coefficients"], dtype=np.float32)
            )
            .log_softmax(1)
            .numpy()
        )
        metrics["old_" + label] = {
            "first_top1": (log.argmax(1) == first).astype(float),
            "first_nll": -log[np.arange(len(first)), first],
        }
        for i, row in enumerate(individuals):
            row["old_" + label + "_turn"] = int(log[i].argmax())
    with (out / "direct_per_solve.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=individuals[0].keys())
        w.writeheader()
        w.writerows(individuals)
    res = compare(metrics, [r["athlete"] for r in test])
    (out / "first_turn_history.json").write_text(json.dumps(res, indent=2) + "\n")


def audit_additional(out):
    people = {r["id"]: r["athlete"] for r in opening.records() if r["split"] == "test"}
    rows = json.loads((out / "additional_per_start.json").read_text())
    actors = [people[r["id"]] for r in rows]
    methods = {}
    for name in ARMS:
        methods[name] = {}
        for k in [1, 3]:
            hits = [r["joint_votes"][0] in r["methods"][name][:k] for r in rows]
            methods[name][f"joint_top{k}"] = np.asarray(hits, dtype=float)
    result = compare(methods, actors)
    athlete = np.asarray(actors)
    names, n = np.unique(athlete, return_counts=True)
    keep = athlete != names[n.argmax()]
    result["exclude_largest_athlete"] = {
        "starts": int(keep.sum()),
        **compare(
            {a: {k: v[keep] for k, v in arm.items()} for a, arm in methods.items()},
            athlete[keep],
        ),
    }
    result["each_athlete_equal_weight"] = compare(
        {
            a: {
                k: np.array([v[athlete == name].mean() for name in names])
                for k, v in arm.items()
            }
            for a, arm in methods.items()
        },
        names,
    )
    result.update(
        starts=len(rows),
        athletes=len(set(actors)),
        largest_athlete_start_count=max(actors.count(a) for a in set(actors)),
    )
    (out / "additional_athlete_intervals.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--which", choices=("direct", "additional", "both"), default="both")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.which in ("direct", "both"):
        audit_direct(args.out)
    if args.which in ("additional", "both"):
        audit_additional(args.out)


if __name__ == "__main__":
    main()
