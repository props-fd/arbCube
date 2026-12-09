"""Identify all optimal next moves for the exact-distance-4 and -6 inputs."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import torch

from subspace import ARCHIVE_SHA, SEED, WEIGHTS, DistanceCertificate, StickerPolicy, expand, replay


def descending_actions(cube, ball, state, d):
    """A child of an exact d start descends iff it reaches the solved radius-3 ball in d-4 moves."""
    mask = []
    for child in state[cube.gather]:
        layer = child.astype(np.uint8)[None]
        for _ in range(d - 4):
            layer = expand(layer, cube.gather)
        ok = any(ball.get(row.tobytes(), 4) <= 3 for row in layer)
        mask.append(ok)
    if not any(mask):
        raise ValueError("No optimal move found for an exactly certified start")
    return np.array(mask)


def audit(archive, results):
    from subspace import digest

    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Unexpected cube archive")
    sys.path.insert(0, str(archive.resolve() / "cubetransfer"))
    from cube import Cube
    from gnn import GNN, Graph

    torch.set_num_threads(1)
    cube = Cube("3333")
    graph = Graph(cube, "cpu")
    ball = DistanceCertificate(cube).dist
    learned = GNN()
    learned.add_puzzle("333")
    with zipfile.ZipFile(archive) as z:
        learned.load_state_dict(
            torch.load(io.BytesIO(z.read(WEIGHTS)), weights_only=True, map_location="cpu")
        )
    torch.manual_seed(SEED)
    random = GNN()
    random.add_puzzle("333")
    groups = {}
    records = []
    for row in map(json.loads, (results / "cases.jsonl").read_text().splitlines()):
        depth = row["exact_qtm"]
        if depth not in (4, 6):
            continue
        state = replay(cube, cube.solved, row["scramble_ids"])
        assert digest(state) == row["endpoint_sha256"]
        optimal = descending_actions(cube, ball, state, depth)
        assert optimal[cube.inv[row["scramble_ids"][-1]]]
        record = {
            "endpoint_sha256": row["endpoint_sha256"],
            "distance": depth,
            "stratum": row["stratum"],
            "optimal_ids": np.flatnonzero(optimal).tolist(),
            "greedy": {},
        }
        with torch.inference_mode():
            for name, model in (("gnn", learned), ("stickers", StickerPolicy()), ("random", random)):
                scores = model(graph, torch.from_numpy(state[None]))[1][0].numpy()
                top = scores == scores.max()
                record["greedy"][name] = float(optimal[top].mean())
        records.append(record)
    for depth in (4, 6):
        for kind in ("embedded", "coupled"):
            subset = [r for r in records if r["distance"] == depth and r["stratum"] == kind]
            groups[f"{depth}/{kind}"] = {
                "n": len(subset),
                "mean_number_optimal_actions": float(np.mean([len(r["optimal_ids"]) for r in subset])),
                "greedy_optimal_probability": {
                    name: float(np.mean([r["greedy"][name] for r in subset]))
                    for name in ("gnn", "random", "stickers")
                },
            }
    (results / "decision_audit.json").write_text(
        json.dumps({"groups": groups, "cases": records}, indent=2) + "\n"
    )
    print(json.dumps(groups, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    args = p.parse_args()
    audit(args.archive, args.out)
