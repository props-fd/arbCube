"""Learn attention over every sticker on an entire layer, including spectator matching."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import torch
from torch import nn
import numpy as np

from run import CopyGraph, audit, color_loss, descriptors, source_transitions
from planner import goal_table, plan

HERE = Path(__file__).resolve().parent


def layer(positions, cubies, desc):
    a, side, i, j, spin = desc
    other = [k for k in range(positions.shape[1]) if k not in (a, i, j)]
    ids = np.flatnonzero(cubies[:, a] == side)
    coords = positions[ids][:, [i, j, a, *other]].copy()
    coords[:, 1] *= spin
    coords[:, 2] *= int(np.sign(side))
    order = np.lexsort(coords.T[::-1])
    return ids[order], tuple(map(tuple, coords[order].tolist()))


class LayerCopy(CopyGraph):
    def __init__(self, allow_spectators=True):
        super().__init__()
        self.spectator_weight = nn.Parameter(torch.tensor(0.0), requires_grad=allow_spectators)

    def forward(self, coordinates):
        x = torch.tensor(coordinates, dtype=torch.float32)
        uv, other = x[:, :2] / 3, x[:, 2:]
        logit = self.query(uv) @ self.key(uv).T / (24**0.5)
        discrepancy = (other[:, None] - other[None, :]).square().sum(-1)
        return (logit + self.spectator_weight * discrepancy).softmax(-1)


def source_examples(cube, transitions):
    desc = descriptors(cube)
    grouped = defaultdict(list)
    for before, after, action in transitions:
        ids, coords = layer(cube.pos, cube.slots[cube.slot_of], desc[action])
        grouped[coords].append(after[ids, None] == before[None, ids])
    return {k: torch.from_numpy(np.stack(v)) for k, v in grouped.items()}


def fit(data, test, seed, use_spectator):
    torch.manual_seed(seed)
    model = LayerCopy(use_spectator)
    opt = torch.optim.AdamW(model.parameters(), lr=0.018)
    for _ in range(140):
        opt.zero_grad()
        loss = color_loss(model, data)
        loss.backward()
        opt.step()
    with torch.no_grad():
        loss = color_loss(model, test).item()
    return model.eval(), dict(test_nll=loss, spectator_coefficient=model.spectator_weight.item())


def gather(cube, net):
    desc = descriptors(cube)
    m = np.tile(np.arange(len(cube.pos)), (len(desc), 1))
    active = np.zeros_like(m, dtype=bool)
    sender_maps = {}
    with torch.no_grad():
        for index, action in enumerate(desc):
            ids, coords = layer(cube.pos, cube.slots[cube.slot_of], action)
            if coords not in sender_maps:
                sender_maps[coords] = net(coords).argmax(-1).numpy()
            m[index, ids] = ids[sender_maps[coords]]
            active[index, ids] = True
    return m, active


def run(study, cases):
    sys.path.insert(0, str(study / "solutions"))
    from puzzle import load_engine, decode_move, encode_move, replay

    torch.set_num_threads(1)
    Cube = load_engine(study.parents[1] / "cubetransfer.zip")
    source = Cube("333")
    exclude = set()
    train = source_examples(
        source, source_transitions(source, 768, np.random.default_rng(87135), exclude)
    )
    held = source_examples(
        source, source_transitions(source, 256, np.random.default_rng(32068), exclude)
    )
    metrics = {"training": {}, "edges": {}, "solves": {}}
    models = {}
    for seed in (0, 1, 2):
        for mode in ("learned", "plane_only"):
            key = f"{mode}_{seed}"
            models[key], metrics["training"][key] = fit(train, held, seed, mode == "learned")
        disabled = LayerCopy()
        disabled.load_state_dict(models[f"learned_{seed}"].state_dict())
        with torch.no_grad():
            disabled.spectator_weight.zero_()
        models[f"disabled_{seed}"] = disabled.eval()
    torch.save(models["learned_0"].state_dict(), HERE / "results/whole_layer.pt")
    rows = [json.loads(line) for line in cases.read_text().splitlines()]
    with (HERE / "results/whole_layer_paths.jsonl").open("w") as out:
        for dim in (3, 4, 5):
            cube = Cube("3" * dim)
            goal = cube.solved.astype("uint8")
            metrics["edges"][dim] = {}
            for key, model in models.items():
                matrix, active = gather(cube, model)
                stats = audit(matrix, active, cube.gather)
                metrics["edges"][dim][key] = stats
                if key != "learned_0" or dim == 3 or stats["bijective_actions"] != cube.M:
                    continue
                table = goal_table(goal, matrix)
                successes = 0
                for row in (r for r in rows if r["dimension"] == dim):
                    state = replay(
                        cube, goal, [decode_move(w, cube) for w in row["scramble"].split()]
                    )
                    path, cost = plan(state, goal, matrix, table)
                    valid = path is not None and bool(
                        np.array_equal(replay(cube, state, path), goal)
                    )
                    successes += valid
                    seq = (
                        None if path is None else " ".join(encode_move(cube.moves[m]) for m in path)
                    )
                    print(
                        json.dumps(
                            dict(
                                **row,
                                solution=seq if valid else None,
                                model_word=seq,
                                expanded=cost,
                            )
                        ),
                        file=out,
                    )
                metrics["solves"][dim] = successes
    (HERE / "results/whole_layer.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics["training"], metrics["solves"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, default=HERE.parents[1] / "dimension_transfer")
    p.add_argument("--cases", type=Path, default=HERE.parent / "cases.jsonl")
    a = p.parse_args()
    run(a.study.resolve(), a.cases)
