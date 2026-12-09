"""Paired, frozen-checkpoint evaluation in the archived Cube engine."""

import argparse
import hashlib
import io
import json
import platform
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
CHECKPOINT = "cubetransfer/out_slot/gnn_333.pt"
ARCHIVE_SHA = "5bb89a55cfcc1133c61c997a8b1f2d197657c38f4cc08b3b7414174706f683bf"
SEED = 462651
HOLDOUT_SEED = 8365173
BUDGETS = {"narrow": (4, 2), "archive_width": (32, 4), "prospective": (32, 4)}


class StickerCount(torch.nn.Module):
    """A physical baseline scoring each move by correctly placed successor stickers."""

    def forward(self, graph, states):
        correct = (states[:, None, :] == graph.solved[graph.P]).sum(-1)
        return None, correct.float(), None


class CenterSwitch(torch.nn.Module):
    """Route each beam state by whether all its centers match their home facets."""

    def __init__(self, pretrained):
        super().__init__()
        self.pretrained = pretrained
        self.stickers = StickerCount()
        self.route_counts = [0, 0]

    def forward(self, graph, states):
        center = graph.k[graph.cube.slot_of] == 1
        misplaced = (states[:, center] != graph.solved[center]).any(-1)
        count = int(misplaced.sum())
        self.route_counts[0] += len(states) - count
        self.route_counts[1] += count
        # Evaluating both constituent policies at the same batch shape keeps
        # floating-point reductions comparable. The mask selects one set of logits.
        logits = torch.where(misplaced[:, None], self.stickers(graph, states)[1],
                             self.pretrained(graph, states)[1])
        return None, logits, None


def endpoint_hash(state):
    return hashlib.sha256(state.astype("uint8").tobytes()).hexdigest()


def sample_starts(cube, depth, regime, total, seed=SEED, seen=None):
    """Draw distinct nonsolved starts within each cell from canonical walks."""
    key = {"all": 0, "outer": 1, "inner": 2}[regime]
    rng = np.random.default_rng([seed, int(cube.name), depth, key])
    outer = np.array([move["outer"] for move in cube.moves])
    eligible = outer if regime == "outer" else np.ones(cube.M, dtype=bool)
    if seen is None:
        seen = set()
    cases = []
    while len(cases) < total:
        last, moves, state = cube.M, [], cube.solved
        for _ in range(depth):
            last = int(rng.choice(np.flatnonzero(cube.allowed[last] & eligible)))
            moves.append(last)
            state = state[cube.gather[last]]
        inner_count = int((~outer[moves]).sum())
        if regime == "inner" and inner_count == 0:
            continue
        signature = endpoint_hash(state)
        if signature in seen or cube.is_solved(state):
            continue
        seen.add(signature)
        cases.append((state, moves, inner_count))
    return cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=HERE.parents[1] / "cubetransfer.zip")
    parser.add_argument("--out", type=Path, default=HERE / "results")
    parser.add_argument("--budget", choices=BUDGETS, default="narrow")
    args = parser.parse_args()
    width, slack = BUDGETS[args.budget]
    prospective = args.budget == "prospective"
    suite_seed = HOLDOUT_SEED if prospective else SEED
    archive = args.archive.resolve()
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Unexpected cube archive. Check the study's version.")
    sys.path.insert(0, str(archive / "cubetransfer"))
    from cube import Cube, PUZZLES
    from gnn import GNN, Graph
    from run import beam_search

    # The archived engine generates an arbitrary (size, dimension) geometry.
    # 555 only needs a registry entry. Its moves and relations use the original code.
    PUZZLES["555"] = (5, 3)
    with zipfile.ZipFile(archive) as source:
        checkpoint = source.read(CHECKPOINT)
    torch.set_num_threads(1)
    fixed = GNN()
    fixed.add_puzzle("333")
    fixed.load_state_dict(torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True))
    torch.manual_seed(SEED)
    random = GNN()
    random.add_puzzle("333")
    models = {"pretrained": fixed, "random": random, "stickers": StickerCount()}
    exclusion = {}
    if prospective:
        models = {"pretrained": fixed, "stickers": StickerCount(), "switch": CenterSwitch(fixed)}
        # Bar every endpoint in the exploratory suite across all depths and regimes.
        previous = args.out / "narrow" / "cases.jsonl"
        for line in previous.read_text().splitlines():
            row = json.loads(line)
            exclusion.setdefault(row["puzzle"], set()).add(row["start_sha256"])
    batch_size = 3
    metadata = {
        "archive_sha256": ARCHIVE_SHA, "checkpoint": CHECKPOINT,
        "checkpoint_sha256": hashlib.sha256(checkpoint).hexdigest(),
        "seed": suite_seed, "width": width, "slack": slack, "batch_size": batch_size,
        "python": platform.python_version(), "torch": str(torch.__version__), "numpy": np.__version__,
        "device": "cpu", "threads": torch.get_num_threads(),
        "parameters": {k: sum(p.numel() for p in v.parameters()) for k, v in models.items()},
        "puzzles": {}, "elapsed_seconds": {},
    }
    output = args.out / args.budget
    output.mkdir(exist_ok=True, parents=True)
    with (output / "cases.jsonl").open("w") as records:
        for puzzle in (("444", "555") if prospective else ("333", "444", "555", "3333")):
            cube = Cube(puzzle, metric="qtm")
            graph = Graph(cube, "cpu")
            inner_available = any(not m["outer"] for m in cube.moves)
            single_sticker = np.bincount(cube.slot_of)[cube.slot_of] == 1
            metadata["puzzles"][puzzle] = {
                "slots": len(cube.slots), "stickers": len(cube.pos), "moves": cube.M,
                "inner_moves": sum(not m["outer"] for m in cube.moves),
            }
            for depth in ((4, 6) if prospective else (2, 4, 6)):
                strata = [("all", 40)] if not inner_available else [
                    ("outer", 20 if puzzle == "444" and depth == 2 else 40), ("inner", 40)
                ]
                for regime, total in strata:
                    cases = sample_starts(cube, depth, regime, total, suite_seed, exclusion.get(puzzle))
                    starts = np.stack([case[0] for case in cases])
                    rows = [{
                        "puzzle": puzzle, "depth": depth, "regime": regime, "index": i,
                        "inner_turns": inner, "scramble": moves,
                        "misplaced_centers": int(((s != cube.solved) & single_sticker).sum()),
                        "start_sha256": endpoint_hash(s),
                        "solutions": {},
                    } for i, (s, moves, inner) in enumerate(cases)]
                    for name, model in models.items():
                        before = time.perf_counter()
                        if name == "switch":
                            model.route_counts = [0, 0]
                        for start in range(0, total, batch_size):
                            block = starts[start:start + batch_size]
                            paths = beam_search(model, graph, block, width, depth + slack)
                            for offset, path in enumerate(paths):
                                # Check against original state and archived destination
                                # permutations independently of beam_search's gather replay.
                                if path is not None:
                                    s = block[offset].copy()
                                    for move in path:
                                        s[cube.perm[move]] = s.copy()
                                    if len(path) > depth + slack or not cube.is_solved(s):
                                        raise AssertionError("Invalid returned solution")
                                rows[start + offset]["solutions"][name] = path
                        metadata["elapsed_seconds"][f"{puzzle}/{depth}/{regime}/{name}"] = (
                            time.perf_counter() - before
                        )
                        if name == "switch":
                            metadata.setdefault("route_counts", {})[f"{puzzle}/{depth}/{regime}"] = {
                                "pretrained": model.route_counts[0], "stickers": model.route_counts[1],
                            }
                    records.writelines(json.dumps(row) + "\n" for row in rows)
                    records.flush()
                    print(puzzle, depth, regime, total, flush=True)
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
