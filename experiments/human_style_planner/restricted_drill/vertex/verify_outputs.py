"""Verify a downloaded Vertex training run against the original board groups."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SUBMITTED_WORKER_SHA256 = "4c16b35aa2b70d99827699161a3f661565e3e6d7d9ccd16b80251d470d852f93"


def main(drill, outputs):
    assert hashlib.sha256((HERE / "worker.py").read_bytes()).hexdigest() == SUBMITTED_WORKER_SHA256
    sys.path.insert(0, str(drill.resolve()))
    from train import unpack
    from worker import score, paired_interval, SEED, EPOCHS

    data = drill / "dataset"
    r = json.loads((outputs / "summary.json").read_text())
    assert r["seed"] == SEED and r["epochs"] == EPOCHS
    assert r["training_decisions"] == 77544 and r["validation_decisions"] == 9692
    assert r["test_boards"] == 3150 and r["test_decisions"] == 12600
    for name, digest in r["dataset_sha256"].items():
        assert hashlib.sha256((data / name).read_bytes()).hexdigest() == digest
    held = np.load(data / "test.npz")
    x, y = unpack(held)
    predictions = np.load(outputs / "predictions.npz")
    assert np.array_equal(predictions["board"], held["board"])
    assert np.array_equal(predictions["optimal"], held["y"])
    rows = np.arange(len(y))
    hits = {}
    torch.set_num_threads(2)
    for kind in ("graph", "rewired", "shared"):
        model = r["models"][kind]
        assert model["optimizer_steps"] == 1672
        assert model["first_gradient_norm"] > 0 and model["peak_cuda_allocated_bytes"] > 0
        assert model["adam_moment_device"] == model["gradient_device"] == "cuda:0"
        path = outputs / model["checkpoint"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == model["checkpoint_sha256"]
        pred = predictions[kind].reshape(-1)
        assert np.all(x[rows,pred,0,0] != 255)
        hits[kind] = y[rows, pred].reshape(len(held["board"]), 4)
        assert int(hits[kind].sum()) == model["test_correct"]
        assert np.isclose(hits[kind].mean(), model["test"]["accuracy"])
        # CPU and CUDA reductions can differ on numerical ties.
        scores = score(path, x, "cpu")
        disagreement = np.abs(scores.max(axis=1) - scores[rows, pred.flatten()])
        assert np.max(disagreement) < 0.002, (kind, np.max(disagreement))
        print(kind, model["test_correct"], "/", len(y), "  CPU replay discrepancies",
              int((scores.argmax(1) != pred).sum()), "max logit difference", float(max(disagreement)))
    for kind in ("rewired", "shared"):
        paired = paired_interval(hits["graph"], hits[kind])
        for metric in ("ci95_pp", "difference_pp"):
            assert np.allclose(paired[metric], r["graph_minus"][kind][metric])
    print("Verified predictions, CUDA evidence, data, checkpoints, and paired intervals.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("outputs", type=Path)
    p.add_argument("--drill-dir", type=Path, default=HERE.parent)
    a = p.parse_args()
    main(a.drill_dir, a.outputs)
