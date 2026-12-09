"""Independent uniform projected cube-state panel generated after freezing the architecture grid."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
import joblib
from bank import open_bank, features, HERE
from engine import build, EDGES, CORNERS, LOCATION
from prepare import label
from score import load_models, graph_scores
from classical_witness import raw_bounds, heuristic, geometry
from pattern_trees import score_tree


def uniform_states(cache, n):
    # Every injective assignment for five edge identities, five flips, and one
    # oriented corner has equally many extensions to a full legal three-cube.
    # Untracked cubies can absorb the parity/orientation constraints.
    rng = np.random.default_rng(560027)
    forbidden = set()
    for name in ["train", "additional", "validation", "extra", "official"]:
        forbidden.update(
            s.tobytes() for s in np.load(cache / f"{name}-labels.npz")["s"]
        )
    edges = np.array([[LOCATION[0][v] for v in group] for group in EDGES])
    corner = np.array([[LOCATION[5][v] for v in group] for group in CORNERS])
    states = []
    while len(states) < n:
        b = min(2000, n - len(states) + 3)
        slots = rng.random((b, 12)).argsort(1)[:, :5]
        pose = edges[slots, rng.integers(2, size=(b, 5))]
        c = corner[rng.integers(8, size=b), rng.integers(3, size=b)]
        for state in np.column_stack([pose, c]).astype(np.int32):
            key = state.tobytes()
            if key not in forbidden:
                forbidden.add(key)
                states.append(state)
                if len(states) == n:
                    break
    return np.array(states)


def main(a):
    torch.set_num_threads(2)
    states = uniform_states(a.cache, a.n)
    outcome = label(build(), states)
    x = features(open_bank(a.cache), states)
    y = outcome["y"]
    result = json.loads((a.out / "summary.json").read_text())
    specs = result["classical"]
    nets, selected = load_models(a.out)
    logits = {
        "tuned_classical": heuristic(raw_bounds(x), specs["weight"], specs["beta"]),
        "linear_classical": geometry(x) @ np.array(specs["linear_weights"]),
    }
    for k, model in nets.items():
        logits[k] = graph_scores(model, x)
    if (a.out / "trees.joblib").exists():
        tree_score = score_tree(joblib.load(a.out / "trees.joblib"), x)
        logits["boosted_trees"] = tree_score
        logits["boosted_plus_classic"] = (
            logits["linear_classical"] + specs["tree_residual"]["weight"] * tree_score
        )
    hits = {k: y[np.arange(len(y)), z.argmax(1)].astype(int) for k, z in logits.items()}
    paired = {}
    rng = np.random.default_rng(5532)
    for k, h in hits.items():
        diff = hits["graph"] - h
        ci = []
        for _ in range(60):
            ci.extend(diff[rng.integers(len(h), size=(100, len(h)))].mean(1))
        paired[k] = {
            "accuracy": float(h.mean()),
            "difference": float(diff.mean()),
            "ci": np.quantile(ci, [0.025, 0.975]).tolist(),
        }
    result = dict(
        n=a.n,
        depth=np.bincount(outcome["d"]).tolist(),
        seed=560027,
        chosen=selected,
        metrics=paired,
    )
    (a.out / "uniform_states.json").write_text(json.dumps(result, indent=2) + "\n")
    np.savez_compressed(
        a.out / "uniform_rows.npz",
        states=states,
        depth=outcome["d"],
        labels=y,
        **{k: v.argmax(1) for k, v in logits.items()},
    )
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--n", type=int, default=12000)
    main(p.parse_args())
