"""Compare four fresh target blocks with four passes over the same first block."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from target import (COUNT, RESULTS, SEEDS, DEFAULT_CACHE, Cube, exclusions, hash_ids, prepare,
                    independent_walks, initialize, save, train_block)

TOTAL = 4 * COUNT


def read_ids(path):
    with gzip.open(path, "rt") as src:
        return src.read().splitlines()


def prepare_new_blocks(size, cache):
    """Make the earlier 32,768 examples an exact prefix and reserve all evaluation endpoints."""
    first = prepare(size, cache)
    prefix = read_ids(RESULTS / f"target_{size}_ids.txt.gz")
    reserved = exclusions(size)
    ids_path = RESULTS / f"target_{size}_n{TOTAL}_ids.txt.gz"
    manifest_path = RESULTS / f"target_{size}_n{TOTAL}_manifest.json"
    folders = [first] + [first / f"block{i}" for i in range(2,5)]
    sentinel = first / "all-four-ready.json"
    if sentinel.exists() and manifest_path.exists() and ids_path.exists():
        stored = json.loads(sentinel.read_text())
        ids = read_ids(ids_path)
        if (len(ids) == len(set(ids)) == TOTAL and ids[:COUNT] == prefix
                and reserved.isdisjoint(ids) and hash_ids(ids) == stored["target_sha256"]
                and hash_ids(sorted(reserved)) == stored["reserved_sha256"]):
            return folders

    cube = Cube(size, 4)
    known_ids = prefix.copy()
    block_seeds = [197628 + size + 10000 * i for i in range(4)]
    for folder, seed in zip(folders[1:], block_seeds[1:]):
        folder.mkdir(parents=True, exist_ok=True)
        states, labels, new_ids = independent_walks(cube, COUNT, seed, reserved.union(known_ids))
        features = np.lib.format.open_memmap(
            folder / "features.npy", mode="w+", dtype=np.float32, shape=(COUNT, cube.M, 59)
        )
        for start in range(0, COUNT, 64):
            features[start:start+64] = cube.features(states[start:start+64])
        features.flush()
        del features
        np.save(folder / "labels.npy", labels)
        known_ids.extend(new_ids)
    assert len(set(known_ids)) == TOTAL and reserved.isdisjoint(known_ids)
    with gzip.GzipFile(filename=str(ids_path), mode="wb", mtime=0) as file:
        file.write(("\n".join(known_ids) + "\n").encode())
    manifest = dict(size=size, dimension=4, training_examples=TOTAL, generator_seeds=block_seeds,
                    reserved_count=len(reserved), reserved_sha256=hash_ids(sorted(reserved)),
                    target_sha256=hash_ids(known_ids), first_block_shared=True, updates=2048)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    sentinel.write_text(json.dumps(manifest) + "\n")
    return folders


def fit_fresh(size, method, seed, folders):
    model = initialize(size, method, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    generator = torch.Generator().manual_seed(seed + 383)
    history = []
    for block, folder in enumerate(folders, 1):
        features = np.load(folder / "features.npy", mmap_mode="r")
        labels = np.load(folder / "labels.npy", mmap_mode="r")
        history.append(train_block(model, optimizer, generator, features, labels))
        if block == 1:
            first = RESULTS / f"target_{size}_{method}_epoch1_seed{seed}.npz"
            with np.load(first) as expected:
                np.testing.assert_array_equal(model.first.weight.detach().numpy().T, expected["w1"])
                np.testing.assert_array_equal(model.first.bias.detach().numpy(), expected["b1"])
                np.testing.assert_array_equal(model.last.weight.detach().numpy()[0], expected["w2"])
    assert np.isfinite(history).all()
    name = f"target_{size}_{method}_n{TOTAL}_epoch1_seed{seed}"
    temporary = RESULTS / (name + ".partial.npz")
    save(model, temporary)
    temporary.replace(RESULTS / (name + ".npz"))
    (RESULTS / (name + "_loss.json")).write_text(json.dumps(history) + "\n")
    print(f"side {size} {method} seed {seed}, 131,072 fresh puzzles", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=("prepare","scratch","transfer"), required=True)
    p.add_argument("--sizes", type=int, nargs="+", default=[2,3,4,5])
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = p.parse_args()
    torch.set_num_threads(1)
    for size in args.sizes:
        folders = prepare_new_blocks(size, args.cache)
        print(f"side {size} four blocks ready", flush=True)
        if args.method != "prepare":
            for seed in SEEDS:
                fit_fresh(size, args.method, seed, folders)
