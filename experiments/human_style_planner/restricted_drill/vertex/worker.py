"""Reproduce the frozen two-face drill benchmark on one NVIDIA CUDA device."""

import argparse
import hashlib
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook
from train import Rank, fit_one, metrics, unpack


ROOT = Path(__file__).resolve().parent
SEED = 4529
EPOCHS = 11


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def score(path, x, device):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    net = Rank(checkpoint["kind"], checkpoint["width"], checkpoint["layers"]).to(device)
    net.load_state_dict(checkpoint["params"])
    net.eval()
    with torch.inference_mode():
        return torch.cat(
            [net(torch.as_tensor(chunk, device=device)).cpu()
             for chunk in np.array_split(x, (len(x) + 511) // 512)]
        ).numpy()


def paired_interval(graph, other):
    by_board = (graph.astype(float) - other.astype(float)).mean(axis=1)
    rng = np.random.default_rng(7302)
    samples = [
        by_board[rng.integers(len(by_board), size=(100, len(by_board)))].mean(axis=1)
        for _ in range(50)
    ]
    lo, hi = np.percentile(np.concatenate(samples), [2.5, 97.5])
    return {"difference_pp": float(100 * by_board.mean()), "ci95_pp": [100 * lo, 100 * hi]}


def main(out):
    if not torch.cuda.is_available():
        raise SystemExit("This worker requires an NVIDIA CUDA device.")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda", 0)
    torch.cuda.set_device(device)
    torch.set_num_threads(2)
    gpu = torch.cuda.get_device_properties(device)
    hardware = {"device": str(device), "accelerator": gpu.name, "cuda": torch.version.cuda,
                "torch": str(torch.__version__), "memory_bytes": gpu.total_memory}
    print("TRAINING_DEVICE", json.dumps(hardware), flush=True)
    train, validation = [unpack(np.load(ROOT / "dataset" / f"{split}.npz"))
                         for split in ("train", "validation")]
    frozen = json.loads((ROOT / "frozen.json").read_text())
    results = {"seed": SEED, "epochs": EPOCHS, "training_decisions": len(train[1]),
               "validation_decisions": len(validation[1]), "hardware": hardware, "models": {}}
    for kind in ("graph", "shared", "rewired"):
        _, width, layers, _ = frozen[kind].split("_")
        width, layers = int(width), int(layers)
        tag = f"{kind}_{width}_{layers}_{SEED}"
        print("TRAINING_START", tag, flush=True)
        evidence = {"optimizer_steps": 0}

        def observe_step(opt, args, kwargs):
            evidence["optimizer_steps"] += 1
            if evidence["optimizer_steps"] == 1:
                parameter = next(p for group in opt.param_groups for p in group["params"]
                                 if p.grad is not None)
                moment = opt.state[parameter]["exp_avg"]
                if not parameter.grad.is_cuda or not moment.is_cuda:
                    raise RuntimeError("Training gradient or Adam moment was outside CUDA")
                evidence.update(gradient_device=str(parameter.grad.device),
                                adam_moment_device=str(moment.device),
                                first_gradient_norm=parameter.grad.norm().item())

        torch.cuda.reset_peak_memory_stats()
        start = monotonic()
        handle = register_optimizer_step_post_hook(observe_step)
        try:
            fit_one(train, validation, kind, width, layers, EPOCHS, SEED, device, out)
        finally:
            handle.remove()
        torch.cuda.synchronize()
        if evidence["optimizer_steps"] != EPOCHS * ((len(train[0]) + 511) // 512):
            raise RuntimeError("Training stopped before it completed every scheduled step")
        evidence.update(seconds=monotonic() - start,
                        peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated())
        print("TRAINING_EVIDENCE", tag, json.dumps(evidence), flush=True)
        results["models"][kind] = {"checkpoint": tag + ".pt", **evidence}

    with np.load(ROOT / "dataset" / "test.npz") as data:
        x, y = unpack(data)
        board = data["board"]
        optimal = data["y"]
    hits = {}
    predictions = {}
    for kind, model in results["models"].items():
        path = out / model["checkpoint"]
        scores = score(path, x, device)
        chosen = scores.argmax(axis=1)
        hits[kind] = y[np.arange(len(y)), chosen].reshape(len(board), 4)
        predictions[kind] = chosen.reshape(len(board), 4).astype(np.uint8)
        model.update(test_correct=int(hits[kind].sum()), test=metrics(scores, y),
                     checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    results.update(test_boards=len(board), test_decisions=len(y),
                   graph_minus={k: paired_interval(hits["graph"], hits[k])
                                for k in ("shared", "rewired")})
    results["dataset_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted((ROOT / "dataset").glob("*.npz"))
    }
    np.savez_compressed(out / "predictions.npz", board=board, optimal=optimal, **predictions)
    write_json(out / "summary.json", results)
    print("TRAINING_COMPLETE", json.dumps(results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    main(parser.parse_args().out)
