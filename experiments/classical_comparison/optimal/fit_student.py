"""Distill or directly supervise a categorical message-passing move scorer."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from native import CubieMessages
from solver import OrientedPieces, Guide

HERE = Path(__file__).resolve().parent


def fit(indices, target, nodes_only):
    torch.manual_seed(101)
    if nodes_only:
        indices = indices[..., 0].contiguous().flatten(2)
    else:
        indices = indices.flatten(2)
    w = torch.nn.Embedding(2521, 1, padding_idx=0)
    with torch.no_grad():
        w.weight.zero_()
    opt = torch.optim.Adam(w.parameters(), lr=0.016)
    for epoch in range(14):
        for batch in torch.randperm(len(indices)).split(96):
            scores = w(indices[batch].long()).squeeze(-1).sum(-1)
            loss = (
                -(target[batch] * scores.log_softmax(-1)).sum(-1).mean()
                + 0.0025 * w.weight.square().sum() / 120
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
    return w.weight.detach().numpy().ravel().copy()


def main(root):
    sys.path.insert(0, str(root / "experiments/dimension_transfer/solutions"))
    from puzzle import color_string, load_engine

    torch.set_num_threads(1)
    cube = load_engine(root / "cubetransfer.zip")("3333")
    pdb = OrientedPieces(cube)
    net = CubieMessages(cube, pdb)
    teacher = Guide(root, cube)
    used = set((HERE.parent / "bonds/results/fitting_ids_4d.txt").read_text().split())
    for p in (root / "experiments/graph_transfer/encoder/results").glob(
        "train_4d*.jsonl"
    ):
        used.update(json.loads(l)["state_sha256"] for l in p.read_text().splitlines())
    starts = set()
    sources = [
        HERE / "results" / s
        for s in (
            "paths.jsonl",
            "confirmation_paths.jsonl",
            "pair_paths.jsonl",
            "contact_paths.jsonl",
        )
    ]
    sources.extend(
        [
            root / "experiments/graph_transfer/cases.jsonl",
            *(HERE.parent / "bonds/results").glob("*paths.jsonl"),
        ]
    )
    for p in sources:
        if p.is_file():
            starts.update(
                json.loads(l)["start"]
                for l in p.read_text().splitlines()
                if l.startswith("{") and l.endswith("}")
            )
    rng = np.random.default_rng(6028317)
    states = []
    labels = []
    keys = []
    while len(states) < 4096:
        walk, actions = cube.walks(64, 10, rng)
        lengths = rng.integers(2, 11, 64)
        for i, d in enumerate(lengths):
            s = walk[i, d - 1].astype(np.uint8)
            k = hashlib.sha256(s.tobytes()).hexdigest()
            if k in used or color_string(s) in starts:
                continue
            used.add(k)
            keys.append(k)
            states.append(s)
            labels.append(int(cube.inv[actions[i, d - 1]]))
            if len(states) == 4096:
                break
    npstates = np.stack(states)
    soft = torch.cat(
        [teacher.policy.logits(x).softmax(-1) for x in np.array_split(npstates, 256)]
    )
    indices = np.empty((len(states), cube.M, 27, 5), dtype=np.int16)
    for i, s in enumerate(states):
        pose = pdb.encode(s)
        moved = pdb.move[:, pose].copy()
        dist = pdb.dist[pdb.piece_ids, moved].copy()
        indices[i] = net.indices(pose, moved, dist)
        if i == 0:
            weights = (
                np.random.default_rng(7)
                .normal(size=net.weights_count)
                .astype(np.float32)
            )
            weights[0] = 0
            np.testing.assert_allclose(
                -net.graph(pose, moved, dist, weights),
                weights[indices[i]].sum((1, 2)),
                atol=1e-5,
            )
    x = torch.from_numpy(indices)
    y = torch.nn.functional.one_hot(torch.tensor(labels), cube.M).float()
    data = {}
    for name, target, node in [
        ("graph_distill", soft, False),
        ("node_distill", soft, True),
        ("graph_direct", y, False),
        ("node_direct", y, True),
    ]:
        t = time.perf_counter()
        data[name] = fit(x, target, node)
        print(name, time.perf_counter() - t, flush=True)
    np.savez(HERE / "results/students.npz", **data)
    (HERE / "results/student_fit_hashes.txt").write_text("\n".join(keys) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    main(p.parse_args().root.resolve())
