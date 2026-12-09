"""Recover sticker-copy edges from 3D color observations and apply them to bigger graphs."""

import argparse
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

from planner import goal_table, plan

HERE = Path(__file__).resolve().parent


def blocks(positions, cubies, descriptor):
    """Candidate senders share every coordinate outside the changing plane."""
    axis, layer, i, j, sign = descriptor
    spectator = [k for k in range(positions.shape[1]) if k not in (i, j)]
    groups = defaultdict(list)
    for sticker in np.flatnonzero(cubies[:, axis] == layer):
        groups[tuple(positions[sticker, spectator])].append(int(sticker))
    for ids in groups.values():
        plane = positions[ids][:, [i, j]].copy()
        plane[:, 1] *= sign
        order = np.lexsort((plane[:, 1], plane[:, 0]))
        yield np.array(ids)[order], tuple(map(tuple, plane[order].tolist()))


def descriptors(cube):
    return [(m["axis"], m["layer"], *m["plane"]) for m in cube.moves]


def source_transitions(cube, count, rng, excluded):
    result = []
    while len(result) < count:
        history, _ = cube.walks(64, 24, rng)
        for state in history[:, -1]:
            key = state.astype("uint8").tobytes()
            if key in excluded:
                continue
            excluded.add(key)
            action = int(rng.integers(cube.M))
            result.append((state, cube.apply(state, action), action))
            if len(result) == count:
                break
    return result


def examples(cube, transitions, reversed_direction=False):
    grouped = defaultdict(list)
    pos, cubies = cube.pos, cube.slots[cube.slot_of]
    for before, after, action in transitions:
        axis, layer, i, j, sign = descriptors(cube)[action]
        desc = (axis, layer, i, j, -sign if reversed_direction else sign)
        for ids, coords in blocks(pos, cubies, desc):
            grouped[coords].append(after[ids, None] == before[None, ids])
    return {k: torch.from_numpy(np.stack(v)) for k, v in grouped.items()}


class CopyGraph(nn.Module):
    """One directed graph-attention layer. Messages are observed sticker colors."""

    def __init__(self):
        super().__init__()
        self.query = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 24))
        self.key = nn.Sequential(nn.Linear(2, 32), nn.Tanh(), nn.Linear(32, 24))

    def forward(self, coordinates):
        x = torch.tensor(coordinates, dtype=torch.float32) / 3
        return (self.query(x) @ self.key(x).T / (24**0.5)).softmax(-1)


def color_loss(model, data):
    loss, n = 0, 0
    for coords, matched in data.items():
        # Sum incoming attention from senders that carry the observed new color.
        p = (matched * model(coords)).sum(-1)
        loss -= p.clamp_min(1e-12).log().sum()
        n += p.numel()
    return loss / n


def fit(train, val, seed):
    torch.manual_seed(seed)
    model = CopyGraph()
    with torch.no_grad():
        before = color_loss(model, val).item()
    opt = torch.optim.AdamW(model.parameters(), lr=0.018)
    for _ in range(140):
        opt.zero_grad()
        loss = color_loss(model, train)
        loss.backward()
        opt.step()
    with torch.no_grad():
        after = color_loss(model, val).item()
    return model.eval(), {"initial_test_nll": before, "final_test_nll": after}


def gather_graph(cube, net=None, analytic=False):
    pos, cubies = cube.pos, cube.slots[cube.slot_of]
    actions = descriptors(cube)
    pred = np.tile(np.arange(len(pos)), (len(actions), 1))
    active = np.zeros_like(pred, dtype=bool)

    @lru_cache(maxsize=None)
    def senders(coords):
        if analytic:
            xy = np.array(coords)
            after = np.column_stack((-xy[:, 1], xy[:, 0]))
            return (xy[:, None, :] == after[None, :, :]).all(axis=-1).argmax(-1)
        if net is None:
            return np.arange(len(coords))
        with torch.no_grad():
            return net(coords).argmax(-1).numpy()

    for action, descriptor in enumerate(actions):
        for ids, coords in blocks(pos, cubies, descriptor):
            active[action, ids] = True
            pred[action, ids] = ids[senders(coords)]
    return pred, active


def audit(gather, active, reference):
    correct = gather == reference
    return dict(
        active_correct=int(correct[active].sum()),
        active_total=int(active.sum()),
        exact_actions=int(correct.all(1).sum()),
        actions=len(gather),
        bijective_actions=int((np.sort(gather, axis=1) == np.arange(gather.shape[1])).all(1).sum()),
    )


def run(study, suite, output):
    sys.path.insert(0, str(study / "solutions"))
    from puzzle import color_string, decode_move, encode_move, load_engine, replay

    torch.set_num_threads(1)
    cube_class = load_engine(study.parents[1] / "cubetransfer.zip")
    source = cube_class("333")
    unique = set()
    raw_train = source_transitions(source, 768, np.random.default_rng(87135), unique)
    raw_test = source_transitions(source, 256, np.random.default_rng(32068), unique)
    train, test = examples(source, raw_train), examples(source, raw_test)
    inverted_train = examples(source, raw_train, True)
    inverted_test = examples(source, raw_test, True)
    models = {}
    metrics = {"source_transitions": [768, 256], "training": {}, "edges": {}, "solves": {}}
    for seed in (0, 1, 2):
        torch.manual_seed(seed)
        models[f"untrained_{seed}"] = CopyGraph().eval()
        net, losses = fit(train, test, seed)
        models[f"trained_{seed}"] = net
        metrics["training"][f"seed_{seed}"] = losses
    models["opposite"], losses = fit(inverted_train, inverted_test, 0)
    metrics["training"]["opposite"] = losses
    output.mkdir(parents=True, exist_ok=True)
    torch.save(models["trained_0"].state_dict(), output / "copy_graph.pt")
    rows = [json.loads(line) for line in suite.read_text().splitlines()]
    with (output / "paths.jsonl").open("w") as out:
        for d in (3, 4, 5):
            cube = cube_class("3" * d)
            goal = cube.solved.astype("uint8")
            matrices = {}
            for name in (*models, "self", "analytic"):
                matrix, active = gather_graph(cube, models.get(name), name == "analytic")
                metrics["edges"].setdefault(d, {})[name] = audit(matrix, active, cube.gather)
                matrices[name] = matrix
            print(d, metrics["edges"][d]["trained_0"], flush=True)
            if d == 3:
                continue
            methods = ("trained_0", "analytic", "self", "opposite")
            unique_tables = {}
            finished = {m: [0, 0] for m in methods}
            for name in methods:
                matrix = matrices[name]
                key = matrix.tobytes()
                if key not in unique_tables:
                    unique_tables[key] = goal_table(goal, matrix)
            for row in (r for r in rows if r["dimension"] == d):
                word = [decode_move(t, cube) for t in row["scramble"].split()]
                start = replay(cube, goal, word)
                assert color_string(start) == row["start"]
                by_matrix, results = {}, {}
                for name in methods:
                    matrix = matrices[name]
                    key = matrix.tobytes()
                    if key not in by_matrix:
                        by_matrix[key] = plan(start, goal, matrix, unique_tables[key])
                    path, cost = by_matrix[key]
                    valid = path is not None and bool(
                        np.array_equal(replay(cube, start, path), goal)
                    )
                    finished[name][0] += int(path is not None)
                    finished[name][1] += int(valid)
                    tokens = (
                        None if path is None else " ".join(encode_move(cube.moves[m]) for m in path)
                    )
                    results[name] = {
                        "solution": tokens if valid else None,
                        "model_word": tokens,
                        "expanded": cost,
                    }
                print(json.dumps(dict(**row, methods=results)), file=out)
            metrics["solves"][d] = finished
            print(d, finished, flush=True)
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=HERE.parents[1] / "dimension_transfer")
    p.add_argument("--cases", type=Path, default=HERE.parent / "cases.jsonl")
    p.add_argument("--output", type=Path, default=HERE / "results")
    opts = p.parse_args()
    run(opts.study.resolve(), opts.cases, opts.output)
