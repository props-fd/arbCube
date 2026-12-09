"""Replicate the graph and edge-operator interactions using frozen probes on fresh 5D starts."""

import argparse
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from relation import cycle
from transfer import (
    HERE,
    SEEDS,
    FeatureMap,
    Policy,
    digest_state,
    prepare_imports,
    read_jsonl,
    search,
    sha,
    write_json,
)

MODES = (
    "source",
    "source_rewired",
    "random",
    "random_rewired",
    "source_cycled",
    "random_cycled",
)
NEW_SEED = 4861934


def run(a):
    engine, color, _, encode, replay = prepare_imports(a.study)
    from puzzle import sample

    Cube = engine(a.archive)
    from gnn import GNN, Graph

    torch.set_num_threads(1)
    cube = Cube("33333")
    g = Graph(cube, "cpu")
    seen_states = {r["start"] for r in read_jsonl(a.cases) if r["dimension"] == 5}
    used = [
        a.study / p
        for p in (
            "solutions/results/paths.jsonl",
            "patches/results/patch_paths.jsonl",
            "patches/results/control_paths.jsonl",
            "patches/results/confirmation_paths.jsonl",
            "constructive/results/deep_paths.jsonl",
        )
    ]
    for file in used:
        seen_states.update(r["start"] for r in read_jsonl(file) if r["dimension"] == 5)
    seen_hash = set()
    for seed in SEEDS:
        seen_hash.update(
            r["state_sha256"] for r in read_jsonl(a.out / f"train_5d_seed{seed}.jsonl")
        )
    records = []
    states = []
    for s, ids in sample(cube, 6, 128 + len(seen_states) + len(seen_hash), NEW_SEED):
        text = color(s)
        digest = digest_state(s)
        if text in seen_states or digest in seen_hash:
            continue
        assert np.array_equal(replay(cube, cube.solved, ids), s)
        states.append(s)
        records.append(
            {
                "dimension": 5,
                "case": len(states),
                "start": text,
                "scramble": " ".join(encode(cube.moves[j]) for j in ids),
                "walk_length": 6,
            }
        )
        if len(states) == 128:
            break
    assert len({r["start"] for r in records}) == len(records) == 128
    testfile = a.out / "replication_cases.jsonl"
    testfile.write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
    )
    states = np.stack(states)
    y = np.zeros((len(MODES), len(SEEDS), 128))
    weights_path = a.out / "readouts_5d.npz"
    protocol_hash = sha((HERE / "replication_protocol.md").read_bytes())
    model_hashes = {weights_path.name: sha(weights_path.read_bytes())}
    with zipfile.ZipFile(a.archive) as archive:
        source = GNN().eval()
        source.add_puzzle("333")
        source.load_state_dict(
            torch.load(
                io.BytesIO(archive.read("cubetransfer/out_slot/gnn_333.pt")),
                weights_only=True,
                map_location="cpu",
            )
        )
    for j, seed in enumerate(SEEDS):
        torch.manual_seed(seed)
        random = GNN().eval()
        extra_path = a.out / f"relation_readouts_5d_seed{seed}.npz"
        model_hashes[extra_path.name] = sha(extra_path.read_bytes())
        with (a.out / f"replication_paths_5d_seed{seed}.jsonl").open("w") as out:
            for i, mode in enumerate(MODES):
                t = time.perf_counter()
                net = source if mode.startswith("source") else random
                if mode.endswith("_cycled"):
                    net = cycle(net)
                    weight, key = extra_path, mode
                else:
                    weight, key = weights_path, f"{seed}_{mode}"
                with np.load(weight) as weights:
                    w = torch.from_numpy(weights[key])
                fmap = FeatureMap(g, mode, net, seed + 21001)
                paths = search(cube, Policy(fmap, w), states)
                for k, (r, s, path) in enumerate(zip(records, states, paths)):
                    if path is not None:
                        assert len(path) <= 8 and cube.is_solved(replay(cube, s, path))
                        y[i, j, k] = 1
                    row = {
                        **r,
                        "mode": mode,
                        "seed": seed,
                        "solution": None
                        if path is None
                        else " ".join(encode(cube.moves[j]) for j in path),
                    }
                    out.write(json.dumps(row, separators=(",", ":")) + "\n")
                out.flush()
                print(
                    seed,
                    mode,
                    int(y[i, j].sum()),
                    round(time.perf_counter() - t, 1),
                    flush=True,
                )
    terms = {m: y[i] for i, m in enumerate(MODES)}
    deltas = {
        "topology_interaction": terms["source"]
        - terms["source_rewired"]
        - terms["random"]
        + terms["random_rewired"],
        "operator_cycle_interaction": terms["source"]
        - terms["source_cycled"]
        - terms["random"]
        + terms["random_cycled"],
    }
    for mode in ("source_rewired", "random", "source_cycled"):
        deltas["source_minus_" + mode] = terms["source"] - terms[mode]
    ix = np.random.default_rng(182501).integers(0, 128, (20000, 128))
    summary = {}
    for name, arr in deltas.items():
        boot = arr.mean(0)[ix].mean(1)
        summary[name] = {
            "estimate": float(arr.mean()),
            "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
            "ci97_5": np.quantile(boot, [0.0125, 0.9875]).tolist(),
        }
    write_json(
        a.out / "replication_summary.json",
        {
            "test_seed": NEW_SEED,
            "bootstrap_seed": 182501,
            "original_known_test_states": len(seen_states),
            "original_training_hashes": len(seen_hash),
            "saved_head_sha256": model_hashes,
            "protocol_sha256": protocol_hash,
            "cases_sha256": sha(testfile.read_bytes()),
            "counts": {
                m: y[i].sum(1).astype(int).tolist() for i, m in enumerate(MODES)
            },
            "paired": summary,
            "complete": int(y.sum()),
            "trials": int(y.size),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--cases", type=Path, default=HERE.parent / "cases.jsonl")
    p.add_argument("--out", type=Path, default=HERE / "results")
    run(p.parse_args())
