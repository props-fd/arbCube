"""Test the transferred assignment between learned linear maps and three graph edge types."""

import argparse
import copy
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from transfer import (
    HERE,
    SEEDS,
    FeatureMap,
    Policy,
    digest_state,
    fit,
    prepare_imports,
    read_jsonl,
    search,
    train_data,
)


def cycle(net):
    net = copy.deepcopy(net)
    with torch.no_grad():
        for layer in net.layers:
            width = layer.W.in_features
            for par in (layer.W.weight, layer.W.bias):
                old = par.detach().clone().reshape(4, width, -1)
                par.copy_(old[[0, 2, 3, 1]].reshape_as(par))
    return net


def run(args):
    engine, color, decode, encode, replay = prepare_imports(args.study)
    Cube = engine(args.archive)
    from gnn import GNN, Graph

    torch.set_num_threads(1)
    with zipfile.ZipFile(args.archive) as f:
        source = GNN().eval()
        source.add_puzzle("333")
        source.load_state_dict(
            torch.load(
                io.BytesIO(f.read("cubetransfer/out_slot/gnn_333.pt")),
                map_location="cpu",
                weights_only=True,
            )
        )
    original = read_jsonl(args.cases)
    for d in args.dimensions:
        cube = Cube("3" * d)
        g = Graph(cube, "cpu")
        rows = [r for r in original if r["dimension"] == d]
        states = np.stack(
            [
                replay(
                    cube, cube.solved, [decode(t, cube) for t in r["scramble"].split()]
                )
                for r in rows
            ]
        )
        excluded = {digest_state(s) for s in states}
        for seed in SEEDS:
            training, labels, _ = train_data(cube, seed, excluded, encode)
            torch.manual_seed(seed)
            random = GNN().eval()
            weights = {}
            with (args.out / f"relation_{d}d_seed{seed}.jsonl").open("w") as f:
                for name, net in (("source_cycled", source), ("random_cycled", random)):
                    t = time.perf_counter()
                    fmap = FeatureMap(g, "source", cycle(net), seed + 21001)
                    w, _ = fit(fmap, training, labels)
                    weights[name] = w.numpy()
                    paths = search(cube, Policy(fmap, w), states)
                    for r, s, path in zip(rows, states, paths):
                        assert r["start"] == color(s)
                        if path is not None:
                            assert len(path) <= 8 and cube.is_solved(
                                replay(cube, s, path)
                            )
                        row = {
                            "dimension": d,
                            "case": r["case"],
                            "seed": seed,
                            "mode": name,
                            "start": r["start"],
                            "scramble": r["scramble"],
                            "solution": None
                            if path is None
                            else " ".join(encode(cube.moves[k]) for k in path),
                        }
                        f.write(json.dumps(row, separators=(",", ":")) + "\n")
                    f.flush()
                    print(
                        d,
                        seed,
                        name,
                        sum(p is not None for p in paths),
                        round(time.perf_counter() - t, 1),
                        flush=True,
                    )
            np.savez_compressed(
                args.out / f"relation_readouts_{d}d_seed{seed}.npz", **weights
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--cases", type=Path, default=HERE.parent / "cases.jsonl")
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--dimensions", type=int, nargs="+", choices=(4, 5), default=[4, 5])
    run(p.parse_args())
