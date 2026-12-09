"""Transfer frozen first-turn rankings to the choice of a cross color and initial pair."""

import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

HERE = Path(__file__).resolve().parent


def make_summaries(x, ordered_logits):
    """Describe the best candidate moves using identical features and ranker capacity."""
    first = x[:, :, 0].astype(np.float32)
    child = x[:, :, 1:].astype(np.float32)
    first_max, first_mean = first.max(-1), first.mean(-1)
    child_max, child_mean = child.max(-1), child.mean(-1)
    c = child_max + 0.25 * child_mean
    order = np.argsort(c, axis=-1, kind="stable")
    b = lambda a: np.take_along_axis(a, order, axis=-1)
    second_max, second_mean = b(child_max), b(child_mean)
    a = np.stack(
        [
            first_max,
            first_mean,
            first.std(-1),
            second_max[:, :, 0],
            second_mean[:, :, 0],
            second_max[:, :, 1],
            second_mean[:, :, 1],
            np.sum(child_max == child_max.min(-1, keepdims=True), -1),
            child_mean.min(-1),
        ],
        -1,
    )
    bank_summary = np.column_stack(
        [
            first_max.min(1),
            second_max[:, :, 0].min(1),
            first_mean.min(1),
            second_mean[:, :, 0].min(1),
            first_max.mean(1),
            second_max[:, :, 0].mean(1),
            np.sum(first_max == first_max.min(1, keepdims=True), 1),
            np.sum(second_max[:, :, 0] == second_max[:, :, 0].min(1, keepdims=True), 1),
        ]
    )
    out = {}
    for k, s in ordered_logits.items():
        idx = np.argsort(-s, axis=1, kind="stable")[:, :3]
        top = np.take_along_axis(s, idx, 1)
        best_features = np.take_along_axis(a, idx[:, :, None], 1)
        out[k] = np.column_stack(
            [
                bank_summary,
                best_features.reshape(len(s), -1),
                top,
                top[:, 0] - top[:, 1],
                s.mean(1),
                s.std(1),
            ]
        ).astype(np.float32)
    return out


def main(a):
    sys.path.insert(0, str(a.models))
    from score import load_models
    from bank import open_bank, features
    from classical_witness import heuristic, raw_bounds, geometry

    torch.set_num_threads(2)
    models, chosen = load_models(a.models / "results")
    data = json.loads((a.models / "results/summary.json").read_text())["classical"]
    bank = open_bank(a.cache)
    nets = {k: v.to(a.device) for k, v in models.items()}
    a.output.mkdir(exist_ok=True, parents=True)
    for split in ("train", "validation", "large", "official"):
        archive = np.load(a.goals / f"{split}.npz")
        states = archive["states"].reshape(-1, 6)
        out = {}
        for start in range(0, len(states), 256):
            x = features(bank, states[start : start + 256])
            logits = {
                "classical": heuristic(raw_bounds(x), data["weight"], data["beta"]),
                "linear_classical": geometry(x) @ np.array(data["linear_weights"]),
            }
            dev_x = torch.as_tensor(x, device=a.device)
            with torch.inference_mode():
                for k, net in nets.items():
                    logits[k] = net(dev_x).cpu().numpy()
            for k, mat in make_summaries(x, logits).items():
                out.setdefault(k, []).append(mat)
        np.savez(
            a.output / f"{split}-features.npz",
            **{k: np.concatenate(rows) for k, rows in out.items()},
        )
        print(split, len(states), flush=True)
    (a.output / "chosen.json").write_text(json.dumps(chosen, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--models", type=Path, default=HERE.parent / "pattern_witness")
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--goals", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    main(p.parse_args())
