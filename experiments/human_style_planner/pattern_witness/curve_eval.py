"""Summarize a fixed-step training-size study on validation and competition starts."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from learner import HERE, Ranker
from score import graph_scores


def main(a):
    rows = []
    torch.set_num_threads(2)
    x = np.load(a.cache / "extra-x.npy")
    y = np.load(a.cache / "extra-labels.npz")["y"]
    for f in sorted((a.out / "curve").glob("*.pt")):
        j = json.loads(f.with_suffix(".json").read_text())
        ck = torch.load(f, weights_only=True, map_location="cpu")
        net = Ranker(ck["mode"], ck["width"])
        net.load_state_dict(ck["state"])
        net.eval()
        logits = graph_scores(net, x)
        hit = y[np.arange(len(y)), logits.argmax(1)]
        rows.append(
            dict(
                kind=ck["mode"],
                pool=j["training_pool"],
                validation_nll=j["validation"][j["selected_epoch"] - 1][0],
                validation_accuracy=j["validation"][j["selected_epoch"] - 1][1],
                official_accuracy=float(hit.mean()),
                updates=j["updates"],
            )
        )
    (a.out / "size_curve.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    main(p.parse_args())
