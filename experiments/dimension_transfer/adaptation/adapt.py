"""Component transfer from 3D to 4D on disjoint inverse-walk examples."""
import argparse
import copy
import csv
import hashlib
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ARCHIVE_SHA = "5bb89a55cfcc1133c61c997a8b1f2d197657c38f4cc08b3b7414174706f683bf"
CHECKPOINT = "cubetransfer/out_slot/gnn_333.pt"
SEEDS = (41, 73, 109)
BUDGETS = (0, 512, 2048)
BATCH = 16
# Initial encoder/head, and whether gradients are allowed through the encoder.
REGIMES = {
    "scratch": ("random", "random", True),
    "head_only": ("random", "source", True),
    "encoder_only": ("source", "random", True),
    "finetune": ("source", "source", True),
    "frozen_random": ("random", "random", False),
    "frozen_source": ("source", "random", False),
}


def digest(state):
    return hashlib.sha256(state.astype("uint8").tobytes()).hexdigest()


def draw(cube, seed, count, seen, balanced):
    rng = np.random.default_rng(seed)
    records, states = [], []
    for i in range(count):
        depth = 2 + i % 7 if balanced else int(rng.integers(2, 9))
        while True:
            walk, moves = cube.walks(1, depth, rng)
            state, path = walk[0, -1], moves[0].tolist()
            key = digest(state)
            if key not in seen and not cube.is_solved(state):
                break
        seen.add(key)
        records.append({"case": i, "depth": depth, "scramble": path, "state_sha256": key,
                        "inverse_move": int(cube.inv[path[-1]])})
        states.append(state)
    return np.stack(states), records


def initialize(random, source, regime):
    enc, head, train_encoder = REGIMES[regime]
    model = copy.deepcopy(random)
    for name, parameter in model.named_parameters():
        encoder = name.startswith(("inp.", "layers."))
        unused = name.startswith(("calib.", "u."))
        if (enc if encoder else head) == "source":
            parameter.data.copy_(source.get_parameter(name).detach())
        parameter.requires_grad_(not unused and (not encoder or train_encoder))
    return model


def write_jsonl(path, records):
    path.write_text("".join(json.dumps(row, separators=(",", ":")) + "\n" for row in records))


def movespec(cube):
    return [{"id": i, "layer_axis": int(m["axis"]), "layer": int(m["layer"]),
             "from_axis": int(m["plane"][0]), "toward_axis": int(m["plane"][1]),
             "sign": int(m["plane"][2]), "inverse_id": int(cube.inv[i])} for i, m in enumerate(cube.moves)]


def evaluate(model, cube, graph, beam_search, states, tests, seed, regime, exposure):
    model.eval()
    labels = np.array([r["inverse_move"] for r in tests])
    with torch.no_grad():
        scores = torch.cat([model(graph, torch.from_numpy(states[i:i + BATCH]))[1]
                            for i in range(0, len(states), BATCH)]).numpy()
    target = scores[np.arange(len(scores)), labels]
    above = (scores > target[:, None] + 1.e-6).sum(1)
    tied = (np.abs(scores - target[:, None]) <= 1.e-6).sum(1)
    rank = above + (tied + 1) / 2.
    top1 = (above == 0) / tied
    idx = np.flatnonzero([r["depth"] == 6 for r in tests])
    paths = []
    for k in range(0, len(idx), 3):
        at = idx[k:k + 3]
        solutions = beam_search(model, graph, states[at], 4, 8)
        for index, path in zip(at, solutions):
            state = states[index].copy()
            if path is not None:
                for move in path:
                    state[cube.perm[move]] = state.copy()
                if len(path) > 8 or not cube.is_solved(state):
                    raise ValueError("Invalid solution")
            paths.append({"case": int(index), "scramble": tests[index]["scramble"], "solution": path})
    summary = {"seed": seed, "regime": regime, "training_states": exposure, "top1": float(top1.mean()),
               "mean_rank": float(rank.mean()), "solved": sum(p["solution"] is not None for p in paths),
               "search_n": len(paths), "rank_n": len(tests)}
    detail = {"seed": seed, "regime": regime, "training_states": exposure,
              "above": above.tolist(), "tied": tied.tolist(), "paths": paths}
    return summary, detail


def main():
    repo = next((p for p in HERE.parents if (p / "cubetransfer.zip").is_file()), None)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=repo / "cubetransfer.zip" if repo else None)
    parser.add_argument("--prior-cases", type=Path,
                        default=repo / "experiments/transfer_audit/results/narrow/cases.jsonl" if repo else None)
    parser.add_argument("--out", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if args.archive is None or args.prior_cases is None:
        parser.error("Supply --archive and --prior-cases when outside an arbCube checkout")
    if hashlib.sha256(args.archive.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Unexpected archive")
    sys.path.insert(0, str(args.archive.resolve() / "cubetransfer"))
    from cube import Cube
    from gnn import GNN, Graph
    from run import beam_search
    torch.set_num_threads(1)
    cube = Cube("3333", metric="qtm")
    graph = Graph(cube, "cpu")
    with zipfile.ZipFile(args.archive) as archive:
        checkpoint = archive.read(CHECKPOINT)
    source = GNN()
    source.add_puzzle("333")
    source.load_state_dict(torch.load(io.BytesIO(checkpoint), map_location="cpu", weights_only=True))
    prior = {r["start_sha256"] for r in map(json.loads, args.prior_cases.read_text().splitlines())
             if r["puzzle"] == "3333"}
    excluded = prior.copy()
    tests, test_records = draw(cube, 881701, 448, excluded, True)
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    write_jsonl(out / "test.jsonl", test_records)
    metadata = {"archive_sha256": ARCHIVE_SHA, "checkpoint_sha256": hashlib.sha256(checkpoint).hexdigest(),
                "prior_cases_sha256": hashlib.sha256(args.prior_cases.read_bytes()).hexdigest(),
                "model_seeds": SEEDS, "test_seed": 881701, "batch_size": BATCH, "epochs": 1,
                "learning_rate": .001, "adamw_weight_decay": .01, "trainable": {},
                "torch": str(torch.__version__), "numpy": np.__version__,
                "threads": torch.get_num_threads(), "moves": movespec(cube)}
    with (out / "paths_ranks.jsonl").open("w") as details, (out / "metrics.csv").open("w", newline="") as table:
        writer = None
        for seed in SEEDS:
            torch.manual_seed(seed)
            random = GNN()
            random.add_puzzle("333")
            training, train_records = draw(cube, 900000 + seed, BUDGETS[-1], excluded.copy(), False)
            write_jsonl(out / f"train_{seed}.jsonl", train_records)
            labels = torch.tensor([r["inverse_move"] for r in train_records])
            for regime in REGIMES:
                model = initialize(random, source, regime)
                trainable = [p for p in model.parameters() if p.requires_grad]
                metadata["trainable"][regime] = sum(p.numel() for p in trainable)
                opt = torch.optim.AdamW(trainable, lr=.001, weight_decay=.01)
                previous = 0
                for exposure in BUDGETS:
                    start_time = time.perf_counter()
                    model.train()
                    for i in range(previous, exposure, BATCH):
                        x = torch.from_numpy(training[i:i + BATCH])
                        logits = model(graph, x)[1]
                        opt.zero_grad()
                        F.cross_entropy(logits, labels[i:i + BATCH]).backward()
                        opt.step()
                    previous = exposure
                    summary, detail = evaluate(model, cube, graph, beam_search, tests, test_records,
                                               seed, regime, exposure)
                    if writer is None:
                        writer = csv.DictWriter(table, fieldnames=list(summary))
                        writer.writeheader()
                    writer.writerow(summary)
                    table.flush()
                    details.write(json.dumps(detail, separators=(",", ":")) + "\n")
                    details.flush()
                    if seed == SEEDS[0] and regime == "finetune" and exposure == BUDGETS[-1]:
                        torch.save(model.state_dict(), out / "finetuned_seed41.pt")
                    print(seed, regime, exposure, summary["solved"], round(time.perf_counter()-start_time, 1), flush=True)
    (out / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
