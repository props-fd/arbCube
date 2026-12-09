"""Generate matched four-dimensional targets and fit a common action scorer."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY / "models"))
sys.path.insert(0, str(STUDY))
from geometry.puzzle import Cube
from scorer import ActionScorer, SEEDS, save
from train import independent_walks

COUNT = 32768
BATCH = 64
RESULTS = HERE / "results"
DEFAULT_CACHE = Path(tempfile.gettempdir()) / "arbcube-32768-feature-cache"


def exclusions(size):
    """Reserve all earlier target, diagnostic, pilot and test endpoints, plus fresh tests."""
    old_training = STUDY / "models/results" / f"target_{size}_ids.txt"
    banned = set(old_training.read_text().splitlines())
    for split in ("pilot", "test"):
        records = STUDY / "solve/results" / f"{split}_{size}.jsonl"
        banned.update(json.loads(line)["state_sha256"] for line in records.read_text().splitlines())
    fresh = (HERE / "eval_data" / f"test_ids_{size}.txt").read_text().splitlines()
    assert fresh and all(len(key) == 64 for key in fresh)
    banned.update(fresh)
    return banned


def hash_ids(ids):
    return hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()


def prepare(size, cache):
    """Cache full-precision features to disk in batches and retain all endpoint hashes."""
    banned = exclusions(size)
    folder = cache / f"side{size}"
    folder.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    manifest_path = folder / "ready.json"
    id_path = RESULTS / f"target_{size}_ids.txt.gz"
    reserved_hash = hash_ids(sorted(banned))
    if manifest_path.exists() and id_path.exists():
        meta = json.loads(manifest_path.read_text())
        with gzip.open(id_path, "rt") as file:
            ids = file.read().splitlines()
        if (len(ids) == len(set(ids)) == COUNT and banned.isdisjoint(ids)
                and hash_ids(ids) == meta["target_sha256"] and reserved_hash == meta["reserved_sha256"]):
            return folder

    cube = Cube(size, 4)
    seed = 197628 + size
    states, labels, ids = independent_walks(cube, COUNT, seed, banned)
    if len(set(ids)) != COUNT or not banned.isdisjoint(ids):
        raise RuntimeError("Target split failed its uniqueness or overlap check")
    features = np.lib.format.open_memmap(
        folder / "features.npy", mode="w+", dtype=np.float32, shape=(COUNT, cube.M, 59)
    )
    for i in range(0, COUNT, 64):
        features[i:i+64] = cube.features(states[i:i+64])
    features.flush()
    np.save(folder / "labels.npy", labels)
    with gzip.GzipFile(filename=str(id_path), mode="wb", mtime=0) as fh:
        fh.write(("\n".join(ids) + "\n").encode())
    meta = dict(size=size, dimension=4, training_examples=COUNT, generator_seed=seed,
                reserved_count=len(banned), reserved_sha256=reserved_hash, target_sha256=hash_ids(ids),
                mean_eligible_moves=float(labels.sum(axis=1).mean()), batch=BATCH, updates=[512, 2048])
    (RESULTS / f"target_{size}_manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    manifest_path.write_text(json.dumps(meta) + "\n")
    return folder


def initialize(size, method, seed):
    """Instantiate identical networks, optionally restoring the complete 3D checkpoint."""
    torch.manual_seed(seed)
    model = ActionScorer(59)
    if method == "transfer":
        with np.load(HERE / "source" / f"side{size}_seed{seed}.npz") as w:
            model.load_state_dict({"first.weight": torch.from_numpy(w["w1"].T),
                                   "first.bias": torch.from_numpy(w["b1"]),
                                   "last.weight": torch.from_numpy(w["w2"][None])})
    return model


def train_block(model, optimizer, generator, features, labels):
    """Take 512 minibatch Adam updates in one seeded permutation of a 32,768-state block."""
    losses = 0.0
    permutation = torch.randperm(COUNT, generator=generator).numpy()
    for offset in range(0, COUNT, BATCH):
        positions = permutation[offset:offset+BATCH]
        logits = model(torch.from_numpy(features[positions]))
        mask = torch.from_numpy(labels[positions])
        log_truth = torch.logsumexp(logits.masked_fill(~mask, -torch.inf), dim=1)
        loss = (torch.logsumexp(logits, dim=1) - log_truth).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses += loss.item()
    return losses / (COUNT // BATCH)


def train(size, method, seed, folder):
    # Read-only memmaps are indexed into ordinary writable arrays before feeding torch.
    features = np.load(folder / "features.npy", mmap_mode="r")
    labels = np.load(folder / "labels.npy", mmap_mode="r")
    assert features.shape[:2] == labels.shape and len(features) == COUNT
    model = initialize(size, method, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    generator = torch.Generator().manual_seed(seed + 383)
    history = []
    for epoch in range(1, 5):
        history.append(train_block(model, optimizer, generator, features, labels))
        if epoch in (1, 4):
            dst = RESULTS / f"target_{size}_{method}_epoch{epoch}_seed{seed}.npz"
            tmp = dst.with_suffix(".partial.npz")
            save(model, tmp)
            tmp.replace(dst)
    if not np.isfinite(history).all():
        raise ArithmeticError(history)
    (RESULTS / f"target_{size}_{method}_seed{seed}_loss.json").write_text(json.dumps(history) + "\n")
    print(f"size {size} {method} seed {seed} loss {history[-1]:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--method", choices=["prepare", "scratch", "transfer"], required=True)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for side in args.sizes:
        folder = prepare(side, args.cache)
        print(f"side {side} verified {COUNT:,} training states", flush=True)
        if args.method != "prepare":
            for seed in SEEDS:
                train(side, args.method, seed, folder)
