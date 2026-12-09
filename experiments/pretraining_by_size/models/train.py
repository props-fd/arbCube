"""Paired size-matched transfer learning, with one architecture and fixed optimization."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from geometry.puzzle import Cube
from scorer import ActionScorer, BUDGETS, RESULTS, SEEDS, checkpoint, save


def fingerprint(state):
    return hashlib.sha256(np.asarray(state, dtype=np.uint8).tobytes()).hexdigest()


def full_words(file, count):
    """Read alternating color and complete solution records from original CFOP shards."""
    with file.open() as f:
        content = (line.strip() for line in f if line.strip())
        for i in range(count):
            yield i, next(content), next(content).split()


def human_examples(cube, path):
    """Three genuine decisions per full solution, using identical row/step selections by side."""
    rng = np.random.default_rng(130082)
    states, labels, manifest = [], [], []
    for row, raw, tokens in full_words(path, 512):
        actions = [action for t in tokens for action in cube.cfop(t)]
        positions = sorted(rng.choice(len(actions), 3, replace=False).tolist())
        st = cube.solved.copy()
        found = {}
        for j in range(len(actions) - 1, -1, -1):
            st = cube.step(st, cube.inv[actions[j]])
            if j in positions:
                found[j] = st.copy()
        if not np.array_equal(cube.replay(st, actions), cube.solved):
            raise AssertionError(f"CFOP replay failed on row {row}")
        if cube.n == 3:
            if not np.array_equal(st, cube.cfop_colors(raw)):
                raise AssertionError(f"Native CFOP start differs at row {row}")
        for j in positions:
            mark = np.zeros(cube.M, np.bool_)
            mark[actions[j]] = True
            states.append(found[j]); labels.append(mark)
        manifest.append([row, positions])
    return np.stack(states), np.stack(labels), manifest


def independent_walks(cube, count, seed, excluded=()):
    """Inverse last-turn labels, including inverses of every commuting suffix choice."""
    rng = np.random.default_rng(seed)
    seen, states, labels, ids = set(excluded), [], [], []
    commute = np.array([[np.array_equal(cube.gather[i][cube.gather[j]], cube.gather[j][cube.gather[i]])
                         for j in range(cube.M)] for i in range(cube.M)])
    while len(states) < count:
        length = int(rng.integers(4, 13))
        word = []
        while len(word) < length:
            a = int(rng.integers(cube.M))
            if word and a == cube.inv[word[-1]]:
                continue
            word.append(a)
        st = cube.replay(cube.solved, word)
        if np.array_equal(st, cube.solved):
            continue
        h = fingerprint(st)
        if h in seen:
            continue
        mark = np.zeros(cube.M, np.bool_)
        for j, a in enumerate(word):
            if all(commute[a, b] for b in word[j+1:]):
                mark[cube.inv[a]] = True
        states.append(st); labels.append(mark); ids.append(h); seen.add(h)
    return np.stack(states), np.stack(labels), ids


def graph_data(cube, states, labels):
    features = [cube.features(states[i:i+16]) for i in range(0, len(states), 16)]
    x = torch.from_numpy(np.concatenate(features, axis=0)).float()
    if not x.isfinite().all() or x.shape[:2] != labels.shape:
        raise ValueError((x.shape, labels.shape))
    return x, torch.from_numpy(labels)


def fit(model, data, epochs, batch_size, rate, order_seed):
    x, y = data
    generator = torch.Generator().manual_seed(order_seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=rate)
    for _ in range(epochs):
        for ix in torch.randperm(len(x), generator=generator).split(batch_size):
            logits = model(x[ix])
            # A label accepts several legal inverses if turns in the original walk commute.
            log_all = torch.logsumexp(logits, dim=1)
            log_truth = torch.logsumexp(logits.masked_fill(~y[ix], -torch.inf), dim=1)
            loss = (log_all - log_truth).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()


def evaluate(model, data):
    x, y = data
    with torch.no_grad():
        lo = model(x)
        correct = y.gather(1, lo.argmax(1, keepdim=True)).flatten()
        ce = torch.logsumexp(lo, dim=1) - torch.logsumexp(lo.masked_fill(~y, -torch.inf), dim=1)
    return {"accuracy": float(correct.float().mean()), "loss": float(ce.mean()),
            "correct": [int(i) for i in correct.tolist()]}


def ids_file(name, ids):
    (RESULTS / name).write_text("\n".join(ids)+"\n")


def run(size, data_path):
    RESULTS.mkdir(exist_ok=True)
    c3, c4 = Cube(size, 3), Cube(size, 4)
    print(f"side {size}: preparing source and target data", flush=True)
    hs, hl, manifest = human_examples(c3, data_path)
    source, sl, si = independent_walks(c3, 2048, 371799 + size, (fingerprint(x) for x in hs))
    target, tl, ti = independent_walks(c4, max(BUDGETS), 803377 + size)
    hold, hold_l, hi = independent_walks(c4, 256, 120774 + size, ti)
    ids_file(f"target_{size}_ids.txt", ti + hi)
    ids_file(f"source_{size}_ids.txt", [fingerprint(s) for s in hs] + si)
    (RESULTS / f"source_{size}_cfop_rows.json").write_text(json.dumps({
        "shard": data_path.name, "sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "indexing": "zero-based row and expanded quarter-turn indices",
        "row_and_indices": manifest})+"\n")
    human_data = graph_data(c3, hs, hl)
    # Keep one in three human examples interleaved during the simulated-3D stage.
    x, y = graph_data(c3, source, sl)
    mixed_data = (torch.cat([x, human_data[0][::3]]), torch.cat([y, human_data[1][::3]]))
    target_data = graph_data(c4, target, tl)
    hold_data = graph_data(c4, hold, hold_l)
    print(f"side {size}: fitting models", flush=True)
    records = {}
    for seed in SEEDS:
        torch.manual_seed(seed)
        source_model = ActionScorer(target_data[0].shape[-1])
        fit(source_model, human_data, 12, 64, 0.005, seed+101)
        fit(source_model, mixed_data, 12, 64, 0.004, seed+207)
        save(source_model, RESULTS / f"source_{size}_seed{seed}.npz")
        for budget in BUDGETS:
            subset = tuple(t[:budget] for t in target_data)
            for method in ("transfer", "scratch"):
                torch.manual_seed(seed)
                model = ActionScorer(target_data[0].shape[-1])
                if method == "transfer":
                    model.load_state_dict(source_model.state_dict())
                fit(model, subset, 20, 64, 0.003, seed+383)
                save(model, checkpoint(size,budget,seed,method))
                records[f"{seed}-{budget}-{method}"] = evaluate(model, hold_data)
            print(f"side {size} seed {seed} target {budget}", flush=True)
    (RESULTS / f"diagnostics_{size}.json").write_text(json.dumps(records)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True,help="path to the native CFOP training.0 shard")
    p.add_argument("--sizes",type=int,nargs="+",default=[2,3,4,5])
    args = p.parse_args()
    torch.set_num_threads(1)
    for size in args.sizes:
        run(size,args.data)
