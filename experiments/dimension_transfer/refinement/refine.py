"""Refine matched eight-turn subwords of complete deep target-puzzle solutions."""

import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "patches"))
sys.path.insert(0, str(ROOT / "solutions"))
from controls import MeanLinear
from patch import MovePatches, PatchNet, PatchPolicy
from puzzle import color_string, decode_move, encode_move, load_engine, replay
from search import beam, perimeter

BLOCK = 8
N_WINDOWS = 10
SEED = 984763
POLICIES = ("stickers", "gnn", "linear")


def simplify(path, inverse):
    """Collapse adjacent powers modulo four; encode a half turn as two canonical quarter turns."""
    powers = []
    for turn in path:
        undo = int(inverse[turn])
        generator = min(turn, undo)
        sign = 1 if turn == generator else -1
        exponent = 0
        if powers and powers[-1][0] == generator:
            _, exponent = powers.pop()
        exponent = (exponent + sign) % 4
        if exponent:
            powers.append((generator, exponent))
    result = []
    for turn, k in powers:
        result.extend([int(inverse[turn])] if k == 3 else [turn] * k)
    return result


def short_table(cube):
    """Shortest whole-permutation realization of each effect available in <=2 quarter turns."""
    identity = np.arange(len(cube.pos), dtype=np.uint16)
    table = {identity.tobytes(): ()}
    gather = cube.gather.astype(np.uint16)
    for a, row in enumerate(gather):
        table[row.tobytes()] = (a,)
    for a, row in enumerate(gather):
        for b, effect in enumerate(row[gather]):
            table.setdefault(effect.tobytes(), (a, b))
    return table


class Stickers:
    def __init__(self, cube):
        self.want = cube.solved[cube.perm]

    def logits(self, states, _):
        return torch.from_numpy((states[:, None, :] == self.want).sum(-1)).float()


def positions(size, state):
    digest = hashlib.sha256(state.encode("ascii")).digest()
    rng = np.random.default_rng([SEED, *np.frombuffer(digest[:8], dtype="<u4").tolist()])
    offset = int(rng.integers(BLOCK))
    starts = np.arange(offset, size - BLOCK + 1, BLOCK)
    if len(starts) < N_WINDOWS:
        raise ValueError("Parent has too few disjoint windows")
    return sorted(map(int, rng.choice(starts, N_WINDOWS, replace=False)))


def text(cube, path):
    return " ".join(encode_move(cube.moves[a]) for a in path)


def one(cube, row, names, table, tails, policies):
    def read(words):
        return [names[t] for t in words.split()]

    before = read(row["solution"])
    start = replay(cube, cube.solved, read(row["scramble"]))
    if (
        len(before) != row["length"]
        or color_string(start) != row["start"]
        or not cube.is_solved(replay(cube, start, before))
    ):
        raise ValueError("Invalid original transcript")
    small = simplify(before, cube.inv)
    ids = np.arange(len(cube.pos), dtype=np.uint16)
    full_effect = replay(cube, ids, before)
    if not np.array_equal(full_effect, replay(cube, ids, small)):
        raise AssertionError("Adjacent simplification changed the full permutation")
    selected = positions(len(small), row["start"])
    methods = ("table", *POLICIES)
    windows = []
    words = {m: [] for m in methods}
    cursor = 0
    for pos in selected:
        segment = small[pos : pos + BLOCK]
        effect = replay(cube, ids, segment)
        relative = replay(cube, cube.solved, [int(cube.inv[a]) for a in reversed(segment)])
        if not cube.is_solved(replay(cube, relative, segment)):
            raise AssertionError("Incorrect relative state construction")
        exact = table.get(effect.tobytes())
        choices = {k: segment for k in methods}
        if exact is not None:
            choices = {k: exact for k in choices}
        data = {
            "offset": pos,
            "original": text(cube, segment),
            "relative_state": color_string(relative),
            "full_effect_sha256": hashlib.sha256(effect.astype("<u2").tobytes()).hexdigest(),
            "table": None if exact is None else text(cube, exact),
            "policies": {},
        }
        for k in POLICIES:
            plain, aided, expanded = beam(cube, relative, policies[k], None, tails, 7, width=4)
            result = {"expanded": int(expanded)}
            for kind, hit in (("plain", plain), ("with_two_turn_finish", aided)):
                if hit is None:
                    result[kind] = None
                    continue
                path = list(hit[0])
                valid = np.array_equal(replay(cube, ids, path), effect)
                if len(path) > 7 or not cube.is_solved(replay(cube, relative, path)):
                    raise AssertionError("Beam returned invalid relative-color solution")
                result[kind] = {
                    "word": text(cube, path),
                    "length": len(path),
                    "same_permutation": bool(valid),
                    "tail_turns": int(hit[2]),
                }
                if valid and len(path) < len(choices[k]):
                    choices[k] = path
            data["policies"][k] = result
        data["selected"] = {}
        for method, chosen in choices.items():
            if not np.array_equal(replay(cube, ids, chosen), effect):
                raise AssertionError(f"Invalid retained replacement {method}")
            words[method].extend(small[cursor:pos])
            words[method].extend(chosen)
            data["selected"][method] = {"word": text(cube, chosen), "saved": len(segment) - len(chosen)}
        windows.append(data)
        cursor = pos + BLOCK
    results = {}
    for method, path in words.items():
        path.extend(small[cursor:])
        if not np.array_equal(replay(cube, ids, path), full_effect) or not cube.is_solved(
            replay(cube, start, path)
        ):
            raise AssertionError("Assembled word did not preserve the original proof")
        results[method] = {
            "length": len(path),
            "saved_after_simplification": len(small) - len(path),
            "solution": text(cube, path),
        }
    return {
        "dimension": cube.d,
        "walk_length": row["walk_length"],
        "start": row["start"],
        "start_sha256": hashlib.sha256(row["start"].encode()).hexdigest(),
        "scramble": row["scramble"],
        "original": row["solution"],
        "original_length": len(before),
        "simplified": text(cube, small),
        "simplified_length": len(small),
        "windows": windows,
        "methods": results,
    }


def experiment(archive, parents, models, out):
    Cube = load_engine(archive)
    torch.set_num_threads(1)
    net = PatchNet().eval()
    net.load_state_dict(torch.load(models / "source_0.pt", map_location="cpu", weights_only=True))
    linear = MeanLinear().eval()
    with torch.no_grad():
        linear.head.weight.copy_(
            torch.tensor(json.loads((models / "controls.json").read_text())["weights"])
        )
    rows = [json.loads(s) for s in parents.read_text().splitlines()]
    expected = {(d, k): 8 for d in (4, 5) for k in (20, 80)}
    if Counter((r["dimension"], r["walk_length"]) for r in rows if r["dimension"] in (4, 5)) != expected:
        raise ValueError("Expected exactly eight parent paths in each of four target cells")
    out.mkdir(parents=True, exist_ok=True)
    with gzip.open(out / "paths.jsonl.gz", "wt", encoding="utf8") as f:
        for dimension in (4, 5):
            cube = Cube("3" * dimension)
            labels = {encode_move(m): i for i, m in enumerate(cube.moves)}
            assert len(labels) == cube.M and all(decode_move(n, cube) == i for n, i in labels.items())
            geom = MovePatches(cube)
            policies = {
                "stickers": Stickers(cube),
                "gnn": PatchPolicy(net, geom, True),
                "linear": PatchPolicy(linear, geom, True),
            }
            table, tails = short_table(cube), perimeter(cube)
            for idx, row in enumerate(r for r in rows if r["dimension"] == dimension):
                record = one(cube, row, labels, table, tails, policies)
                f.write(json.dumps(record) + "\n")
                f.flush()
                print(
                    dimension,
                    idx,
                    record["original_length"],
                    record["simplified_length"],
                    [v["saved_after_simplification"] for v in record["methods"].values()],
                    flush=True,
                )
    provenance = {
        "archive_sha256": hashlib.sha256(archive.read_bytes()).hexdigest(),
        "parents_sha256": hashlib.sha256(parents.read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256((models / "source_0.pt").read_bytes()).hexdigest(),
        "linear_control_sha256": hashlib.sha256((models / "controls.json").read_bytes()).hexdigest(),
        "width": 4,
        "cap": 7,
        "windows_per_parent": N_WINDOWS,
        "window_length": BLOCK,
        "selection_seed": SEED,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
    }
    (out / "metadata.json").write_text(json.dumps(provenance, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--parents", type=Path, default=ROOT / "constructive/results/deep_paths.jsonl")
    p.add_argument("--models", type=Path, default=ROOT / "patches/results")
    p.add_argument("--out", type=Path, default=HERE / "results")
    args = p.parse_args()
    experiment(args.archive, args.parents, args.models, args.out)
