"""Evaluate validation-selected models with paired intervals on competition and independent starts."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from observations import HERE, ROOT
from classical import scores
from train_relations import Network

sys.path.insert(0, str(ROOT / "pattern_witness"))
from score import cluster


def selected(out):
    best = {}
    for p in out.glob("*.json"):
        obj = json.loads(p.read_text())
        if not all(k in obj for k in ("kind", "validation", "width", "seed")):
            continue
        kind = obj["kind"]
        if kind.startswith("v_"):
            continue
        candidate = (min(v[0] for v in obj["validation"]), p.stem)
        if kind not in best or candidate < best[kind]:
            best[kind] = candidate
    return {k: v[1] for k, v in best.items()}


def network(out, stem):
    ck = torch.load(out / f"{stem}.pt", weights_only=True, map_location="cpu")
    model = Network(ck["kind"], ck["width"])
    model.load_state_dict(ck["state"])
    return model.eval()


def model_rank(model, x, mask=None, batch=128):
    x = torch.as_tensor(x)
    if mask is not None:
        x = torch.cat([x, torch.as_tensor(mask).reshape(len(x), 18, 100)], -1)
    with torch.inference_mode():
        return torch.cat([model(chunk) for chunk in x.split(batch)]).numpy()


def main(a):
    torch.set_num_threads(2)
    chosen = selected(a.out)
    report = {"chosen": chosen, "panels": {}}
    graph_names = [k for k in ["graph", "conflict_graph"] if k in chosen]
    if not graph_names:
        return
    for split in ["extra", "fresh", "official"]:
        labels = np.load(
            (a.cache if split == "fresh" else a.labels) / f"{split}-labels.npz"
        )
        y = labels["y"]
        d = labels["d"]
        x = np.load(a.cache / f"{split}.npy")
        mask = np.load(a.cache / f"{split}-mask.npy")
        classical = scores(x, a.out)
        logits = {k: v.argmax(1) for k, v in classical.items()}
        for kind, stem in chosen.items():
            logits[kind] = model_rank(
                network(a.out, stem), x, mask if kind.startswith("conflict") else None
            ).argmax(1)
        mixed = a.cache / f"{split}-mixed-pred.npy"
        if mixed.exists():
            logits["mixed_classical"] = np.load(mixed)
        groups = (
            np.load(a.labels / "meta.npz")["competitions"]
            if split == "extra"
            else np.arange(len(y))
        )
        _, inv = np.unique(groups, return_inverse=True)
        hits = {k: y[np.arange(len(y)), pred].astype(int) for k, pred in logits.items()}
        metrics = {
            k: {
                "accuracy": float(h.mean()),
                "correct": int(h.sum()),
                "hard_d9": float(h[d >= 9].mean()),
            }
            for k, h in hits.items()
        }
        eff = {
            g: {k: cluster(hits[g] - v, inv) for k, v in hits.items() if g != k}
            for g in graph_names
        }
        report["panels"][split] = dict(
            n=len(y), groups=len(set(groups)), metrics=metrics, graph_minus=eff
        )
        np.savez_compressed(
            a.out / f"{split}_rows.npz", states=labels["s"], labels=y, d=d, **logits
        )
        print(
            split, {k: round(v["accuracy"], 4) for k, v in metrics.items()}, flush=True
        )
    (a.out / "score.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", required=True, type=Path)
    p.add_argument("--labels", required=True, type=Path)
    p.add_argument("--out", type=Path, default=HERE / "results")
    with threadpool_limits(limits=2):
        main(p.parse_args())
