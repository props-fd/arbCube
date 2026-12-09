"""Report graph minus retrained edge-scrambled control at each matched width."""

import argparse, json
from pathlib import Path
import numpy as np
import torch
from learner import HERE, Ranker
from score import graph_scores, cluster


def main(a):
    torch.set_num_threads(2)
    x = np.load(a.cache / "extra-x.npy")
    y = np.load(a.cache / "extra-labels.npz")["y"]
    _, inv = np.unique(
        np.load(a.cache / "meta.npz")["competitions"], return_inverse=True
    )
    result = {}
    for width in [12, 24]:
        hit = {}
        counts = []
        for name in ["graph", "rewired"]:
            file = a.out / f"{name}_{width}_199999_438.pt"
            ck = torch.load(file, weights_only=True, map_location="cpu")
            m = Ranker(name, width)
            m.load_state_dict(ck["state"])
            m.eval()
            counts.append(sum(p.numel() for p in m.parameters()))
            hit[name] = y[np.arange(len(y)), graph_scores(m, x).argmax(1)].astype(int)
        assert len(set(counts)) == 1
        result[width] = {
            "parameters_each": counts[0],
            "accuracy": {k: float(q.mean()) for k, q in hit.items()},
            "graph_minus_rewired": cluster(hit["graph"] - hit["rewired"], inv),
        }
    (a.out / "paired_width.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    main(p.parse_args())
