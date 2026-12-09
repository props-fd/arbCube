"""Compare frozen 3D graph checkpoints under geometric and counterfactual neighborhoods."""

import argparse
import hashlib
import itertools
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
DEFAULT_STUDY = HERE.parents[1] / "dimension_transfer"
MODES = ("grid", "rewired", "self")
REWIRE = (8, 1, 6, 3, 4, 5, 0, 7, 2)


def rewire(adj):
    p = list(REWIRE)
    result = adj[p][:, p]
    assert sorted(p) == list(range(9))
    assert torch.equal((result > 0).sum(1), (adj > 0).sum(1))
    assert int(((result > 0) & (adj > 0)).sum().item()) == 12  # six undirected edges
    return result


def matched_rewirings(adj):
    """Exhaust the eight distinct reassignments with six true edges."""
    corners, sides = (0, 2, 6, 8), (1, 3, 5, 7)
    observed = {}
    for c in itertools.permutations(corners):
        for b in itertools.permutations(sides):
            p = np.arange(9)
            p[list(corners)], p[list(sides)] = c, b
            matrix = adj[p][:, p]
            if int(((matrix > 0) & (adj > 0)).sum()) == 12:
                observed.setdefault(matrix.numpy().tobytes(), (p.tolist(), matrix))
    assert len(observed) == 8
    existing = rewire(adj).numpy().tobytes()
    return [pair for k, pair in observed.items() if k != existing]


class Features:
    """Cache descriptors shared by all checkpoint and intervention arms within one puzzle."""

    def __init__(self, geometry):
        self.geometry = geometry
        self.items = OrderedDict()

    def clear(self):
        self.items.clear()

    def describe(self, states, local):
        keys = [s.tobytes() for s in states]
        missing = {
            key: state for key, state in zip(keys, states) if key not in self.items
        }
        if missing:
            block = self.geometry.describe(np.stack(list(missing.values())), local)
            for key, features in zip(missing, block):
                self.items[key] = features.clone()
        out = torch.stack([self.items[key] for key in keys])
        for key in keys:
            self.items.move_to_end(key)
        while len(self.items) > 128:
            self.items.popitem(last=False)
        return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, default=DEFAULT_STUDY)
    ap.add_argument("--archive", type=Path)
    ap.add_argument("--cases", type=Path, default=HERE.parent / "cases.jsonl")
    ap.add_argument("--dimension", type=int, choices=(3, 4, 5), required=True)
    ap.add_argument("--output", type=Path, default=HERE / "results")
    ap.add_argument(
        "--rewires",
        action="store_true",
        help="Evaluate seven additional matched rewires on the chosen source seed",
    )
    ap.add_argument("--rewire-seed", type=int, choices=(0, 1, 2), default=0)
    args = ap.parse_args()
    sys.path.insert(0, str(args.study / "patches"))
    from patch import MovePatches, PatchNet, PatchPolicy
    from puzzle import color_string, decode_move, load_engine, replay, witnesses
    from search import beam, pack

    torch.set_num_threads(1)
    archive = args.archive or args.study.parents[1] / "cubetransfer.zip"
    Cube = load_engine(archive)
    d = args.dimension
    cube = Cube("3" * d)
    cache = Features(MovePatches(cube))
    policies = {}
    digests = {}
    layout_permutations = {}
    for seed in (args.rewire_seed,) if args.rewires else (0, 1, 2):
        checkpoint = args.study / "patches/results" / f"source_{seed}.pt"
        digests[seed] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if args.rewires:
            template = PatchNet()
            layouts = matched_rewirings(template.adj)
            choices = [
                (f"matched_{i}", matrix) for i, (_, matrix) in enumerate(layouts)
            ]
            layout_permutations = {
                f"matched_{i}_{seed}": p for i, (p, _) in enumerate(layouts)
            }
        else:
            choices = [(mode, None) for mode in MODES]
        for mode, alternate in choices:
            net = PatchNet()
            net.load_state_dict(
                torch.load(checkpoint, weights_only=True, map_location="cpu")
            )
            if alternate is not None:
                net.adj.copy_(alternate)
            if mode == "rewired":
                net.adj.copy_(rewire(net.adj))
            if mode == "self":
                net.adj.copy_(torch.eye(9))
            policies[f"{mode}_{seed}"] = PatchPolicy(net.eval(), cache, True)
    records = [json.loads(line) for line in args.cases.read_text().splitlines()]
    cases = [r for r in records if r["dimension"] == d]
    assert len(cases) == len({r["start"] for r in cases}) == 128
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dimension": d,
        "cap": 8,
        "beam_width": 4,
        "permutation": REWIRE,
        "training_digests": digests,
        "case_digest": hashlib.sha256(args.cases.read_bytes()).hexdigest(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    if args.rewires:
        metadata["layout_permutations"] = layout_permutations
    stem = f"{d}d_rewires" if args.rewires else f"{d}d"
    if args.rewires and args.rewire_seed:
        stem += f"_seed{args.rewire_seed}"
    (args.output / f"{stem}_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )
    with (args.output / f"{stem}.jsonl").open("w") as out:
        for case in cases:
            cache.clear()
            scramble = [decode_move(m, cube) for m in case["scramble"].split()]
            state = replay(cube, cube.solved, scramble)
            assert (
                len(scramble) == 6
                and color_string(state) == case["start"]
                and all(witnesses(cube, state))
            )
            row = dict(case, methods={})
            for name, policy in policies.items():
                found, _, expanded = beam(cube, state, policy, None, {}, 8, width=4)
                row["methods"][name] = pack(cube, state, found, expanded)
            out.write(json.dumps(row, separators=(",", ":")) + "\n")
            if case["case"] % 16 == 0:
                out.flush()
                print(d, case["case"], flush=True)


if __name__ == "__main__":
    main()
