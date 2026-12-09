"""Fixed-budget 1, 3 or 6 distinct five-piece pattern distances per observed position."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from learner import fit, HERE
from score import load_models, graph_scores, cluster
from classical_witness import select_classical, heuristic, raw_bounds, geometry

# Record the all-five-edges pattern first (omit the corner), then two corner-containing
# patterns omitting opposite cross edges. Repeat surviving columns to preserve model capacity.
COLUMNS = {1: [5] * 6, 3: [5, 0, 2] * 2, 6: list(range(6))}


def masked(local, base, index, count):
    local.mkdir(parents=True, exist_ok=True)
    for split in ["train", "validation"]:
        f = base / f"{split}-x.npy"
        x = np.load(f, mmap_mode="r")
        n = min(count, len(x)) if split == "train" else len(x)
        np.save(local / f"{split}-x.npy", x[:n, ..., index])
        p = local / f"{split}-labels.npz"
        if not p.exists():
            np.savez_compressed(p, y=np.load(base / f"{split}-labels.npz")["y"][:n])


def main(a):
    meta = np.load(a.cache / "meta.npz")
    _, ix = np.unique(meta["competitions"], return_inverse=True)
    y = np.load(a.cache / "extra-labels.npz")["y"]
    vy = np.load(a.cache / "validation-labels.npz")["y"]
    out = {}
    for k, cols in COLUMNS.items():
        folder = a.out / "coverage" / str(k)
        if k < 6:
            local = a.cache / f"coverage-{k}"
            masked(local, a.cache, cols, 30000)
            folder.mkdir(parents=True, exist_ok=True)
            args = argparse.Namespace(
                cache=local,
                out=folder,
                count=30000,
                seed=606,
                rows_per_epoch=6000,
                epochs=12,
                modes=["graph", "move_mlp"],
                width=[12],
                batch=256,
                device=a.device,
            )
            fit(args)
            nets, _ = load_models(folder)
        else:
            from learner import Ranker

            nets = {}
            for mode in ["graph", "move_mlp"]:
                weights = torch.load(
                    a.out / "curve" / f"{mode}_12_30000_606.pt",
                    weights_only=True,
                    map_location="cpu",
                )
                m = Ranker(mode, 12)
                m.load_state_dict(weights["state"])
                nets[mode] = m.eval()
        xv = np.load(a.cache / "validation-x.npy", mmap_mode="r")[..., cols]
        x = np.load(a.cache / "extra-x.npy", mmap_mode="r")[..., cols]
        c = select_classical(xv, vy)
        logits = {
            "classic": heuristic(raw_bounds(x), c["weight"], c["beta"]),
            "linear_classic": geometry(x) @ c["linear_weights"],
        }
        for mode, m in nets.items():
            logits[mode] = graph_scores(m, x)
        hit = {
            name: y[np.arange(len(y)), z.argmax(1)].astype(int)
            for name, z in logits.items()
        }
        out[k] = {
            "distinct_tables": k,
            "omitted_piece_ids": sorted(set(cols)),
            "raw_table_memory_bytes": k * 24**5,
            "distance_lookups_per_root": 18 * 16 * k,
            "parameter_count": {
                n: sum(p.numel() for p in m.parameters()) for n, m in nets.items()
            },
            "accuracy": {n: float(h.mean()) for n, h in hit.items()},
            "graph_minus": {
                n: cluster(hit["graph"] - h, ix) for n, h in hit.items() if n != "graph"
            },
        }
        print(k, out[k], flush=True)
    (a.out / "coverage.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--device", default="cpu")
    main(p.parse_args())
