"""Inference ablations of the frozen physical graph with independent edge-realization seeds."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from learner import Ranker, HERE
from score import graph_scores, cluster


def main(a):
    torch.set_num_threads(2)
    chosen = json.loads((a.out / "summary.json").read_text())["selected"]["graph"]
    ck = torch.load(a.out / (chosen + ".pt"), map_location="cpu", weights_only=True)
    x = np.load(a.cache / "extra-x.npy")
    y = np.load(a.cache / "extra-labels.npz")["y"]
    _, ix = np.unique(
        np.load(a.cache / "meta.npz")["competitions"], return_inverse=True
    )
    result = {}
    hits = {}
    for arm in [
        "physical",
        "without_return",
        *[f"rewire_{s}" for s in (7, 17, 27, 37, 47)],
    ]:
        model = Ranker("graph", ck["width"])
        model.load_state_dict(ck["state"])
        model.eval()
        if arm == "without_return":
            model.mode = "no_return"
        if arm.startswith("rewire"):
            seed = int(arm.split("_")[1])
            model.mode = "rewired"
            # Remove the semantic correspondence between each continuation's pattern effect and its own embedding.
            model.shuffle.copy_(
                torch.tensor(
                    np.stack(
                        [
                            np.random.default_rng(seed + p).permutation(15)
                            for p in range(6)
                        ],
                        1,
                    )
                )
            )
        z = graph_scores(model, x)
        hits[arm] = y[np.arange(len(y)), z.argmax(1)].astype(int)
        result[arm] = dict(
            accuracy=float(hits[arm].mean()),
            physical_minus=cluster(hits["physical"] - hits[arm], ix),
        )
    result["note"] = (
        "Weights frozen to the physical model in every intervention. This measures functional sensitivity under interventions, not the achievable performance after refitting."
    )
    (a.out / "message_audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    main(p.parse_args())
