"""Graph-edge interventions, conditional error analysis and stronger perimeter control."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

from features import Featurizer
from scores import SearchGNN, score1

HERE = Path(__file__).resolve().parent


def evaluate(repo):
    sys.path.insert(0, str(repo / "experiments/dimension_transfer/solutions"))
    from puzzle import load_engine

    cube = load_engine(repo / "cubetransfer.zip")("3333")
    engine = Featurizer(cube)
    ds = np.load(HERE / "results/cases.npz")
    t = ds["split"] == "test"
    x = ds["states"][t]
    y = ds["good"][t]
    depth = ds["depth"][t]
    graph = torch.load(HERE / "results/search_gnn.pt", weights_only=True)
    scale = graph["scale"].numpy()
    center = graph["mean"].numpy()
    model = SearchGNN(len(scale))
    model.load_state_dict(graph["net"])
    model.eval()
    torch.set_num_threads(1)
    allowed = np.arange(cube.M)[None, :] != cube.inv[:, None]
    mask = torch.from_numpy(allowed)
    seeds = (521, 2073, 8843)
    rngs = [np.random.default_rng(s) for s in seeds]
    root_scores = []
    shuffled_scores = [[] for seed in seeds]
    first = []
    second = []
    for i in range(0, len(x), 8):
        obs = engine(x[i : i + 8])
        after, leaves = obs[1][:, :, 2].astype(np.int32), obs[2][:, :, :, 2].astype(np.int32)
        leaves[:, ~allowed] = 99999
        first.append(-after)
        second.append(-leaves.min(-1) * 10000 - after)
        batch = tuple(torch.from_numpy((a - center).astype("float32") / scale) for a in obs)
        with torch.no_grad():
            root_scores.append(model(*batch, mask).numpy())
            for out, rng in zip(shuffled_scores, rngs):
                # Permute parents for full child bags, including the bag's original
                # illegal reverse edge, preserving every observed leaf and branch size.
                shuffled = np.stack([rng.permutation(cube.M) for _ in range(len(obs[0]))])
                # Rotate the grandchild index so each bag's disallowed reverse is again in the correct column.
                leaves = np.empty_like(obs[2])
                for b in range(len(shuffled)):
                    for m, other in enumerate(shuffled[b]):
                        leaves[b, m] = np.roll(
                            obs[2][b, other], int(cube.inv[m] - cube.inv[other]), axis=0
                        )
                z = torch.from_numpy((leaves - center).astype("float32") / scale)
                out.append(model(batch[0], batch[1], z, mask).numpy())
    rs = np.concatenate(root_scores)
    cs = np.vstack(second)
    assert np.allclose(rs, np.load(HERE / "results/test_scores.npz")["search_gnn"], atol=1e-4)
    c = score1(cs, y)
    g = score1(rs, y)
    tied = (cs == cs.max(1, keepdims=True)).sum(1) > 1
    shuffle = np.stack([score1(np.vstack(v), y) for v in shuffled_scores])
    rng = np.random.default_rng(3708)

    def paired(a, b):
        d = a - b
        boots = np.stack([rng.choice(d[depth == k], (10000, 256)).mean(1) for k in (4, 5, 6)]).mean(
            0
        )
        return dict(difference=d.mean(), ci95=np.quantile(boots, [0.025, 0.975]).tolist())

    plus3_c = np.where(depth <= 5, 1, c)
    plus3_g = np.where(depth <= 5, 1, g)
    scores = dict(
        gnn=g, pdb=c, rewired_mean=shuffle.mean(0), gnn_perimeter3=plus3_g, pdb_perimeter3=plus3_c
    )
    other = np.load(HERE / "results/transfer_metrics.npz")
    for name in other:
        scores[name] = other[name]
    summary = {
        "accuracy": {k: float(v.mean()) for k, v in scores.items()},
        "paired": {
            k: paired(g, v)
            for k, v in scores.items()
            if k not in ("gnn", "gnn_perimeter3", "pdb_perimeter3")
        },
        "perimeter3_contrast": paired(plus3_g, plus3_c),
        "by_classical_tie": {
            str(b): dict(
                count=int((tied == b).sum()),
                gnn=float(g[tied == b].mean()),
                classical=float(c[tied == b].mean()),
            )
            for b in (True, False)
        },
        "method": "A depth-three goal table plus the full radius-two graph gives exact first actions for every state at true distance <=5. At true distance 6 it has no entries in the query neighborhood, so the prespecified PDB or GNN ranks the first move.",
    }
    np.savez_compressed(HERE / "results/conditional.npz", **scores)
    (HERE / "results/controls.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["accuracy"], summary["perimeter3_contrast"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, default=HERE.parents[2])
    evaluate(p.parse_args().repo.resolve())
