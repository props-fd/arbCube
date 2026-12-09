"""Train matched neighborhood controls on the original 3D patch experiment's data."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent


def digest(a):
    return hashlib.sha256(np.asarray(a).tobytes()).hexdigest()


def prepare(study, archive):
    sys.path.insert(0, str(study / "patches"))
    from patch import MovePatches, load_engine, sample, source_data

    cube = load_engine(archive)("333")
    excluded = {
        s.astype("uint8").tobytes()
        for k in (4, 6, 8)
        for s, _ in sample(cube, k, 48, 513280)
    }
    train, y = source_data(cube, 16384, 1865, excluded)
    val, vy = source_data(cube, 2048, 4241, excluded)
    geometry = MovePatches(cube)

    def describe(states):
        return torch.cat(
            [
                geometry.describe(chunk, True)
                for chunk in np.array_split(states, len(states) // 256)
            ]
        )

    return (
        describe(train),
        y,
        describe(val),
        vy,
        {
            "training_states_sha256": digest(train),
            "validation_states_sha256": digest(val),
            "training_labels_sha256": digest(y),
            "validation_labels_sha256": digest(vy),
        },
    )


def fit(seed, topology, tensors, provenance, result):
    from patch import PatchNet

    torch.manual_seed(seed)
    model = PatchNet()
    if topology == "self":
        model.adj.copy_(torch.eye(9))
    elif topology == "rewired":
        graph = json.loads((HERE / "rewiring.json").read_text())
        p = graph["permutation"]
        model.adj.copy_(model.adj[p][:, p])
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    x, y, vx, vy = tensors
    losses = []
    best = float("inf")
    for epoch in range(16):
        for batch in torch.randperm(len(x)).split(256):
            loss = nn.functional.cross_entropy(model(x[batch]), y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            validation_loss = nn.functional.cross_entropy(model(vx), vy).item()
        losses.append(validation_loss)
        if validation_loss < best:
            best = validation_loss
            weights = {k: w.detach().clone() for k, w in model.state_dict().items()}
    output = result / f"{topology}_{seed}.pt"
    torch.save(weights, output)
    report = {
        **provenance,
        "source_dimension": 3,
        "training_states": len(y),
        "validation_states": len(vy),
        "parameters": sum(p.numel() for p in model.parameters()),
        "adjacency": weights["adj"].tolist(),
        "seed": seed,
        "topology": topology,
        "selected_epoch": int(np.argmin(losses)) + 1,
        "validation_losses": losses,
        "checkpoint_sha256": hashlib.sha256(output.read_bytes()).hexdigest(),
    }
    (result / f"{topology}_{seed}.json").write_text(json.dumps(report, indent=2) + "\n")
    print(topology, seed, min(losses), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-study", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument(
        "--topology", choices=("self", "rewired", "grid"), required=True
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_num_threads(1)
    x, y, vx, vy, metadata = prepare(args.prior_study.resolve(), args.archive)
    (HERE / "results").mkdir(exist_ok=True)
    for seed in args.seeds:
        fit(seed, args.topology, (x, y, vx, vy), metadata, HERE / "results")
