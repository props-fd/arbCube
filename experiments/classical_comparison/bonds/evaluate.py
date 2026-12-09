"""Replay and compare complete 4D solves using identical search with distinct move scores."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from pose import FrameGraph, MoveGraphNet, hand_scores
from train import HERE, ROOT, engine, key

sys.path.insert(0, str(HERE.parent / "pdb"))
import benchmark
from cubie_table import CubieTables


class Scorer:
    def __init__(self, graph, label):
        self.graph, self.label = graph, label
        self.model = None
        if label.endswith(("graph", "node")):
            kind = label.split("_")[-1]
            self.model = MoveGraphNet(kind)
            self.model.load_state_dict(
                torch.load(HERE / "results" / f"{label}.pt", weights_only=True, map_location="cpu")
            )
            self.model.eval()

    @torch.inference_mode()
    def logits(self, states):
        x = self.graph.signatures(states)
        if self.model is not None:
            return self.model(torch.from_numpy(x))
        return torch.from_numpy(np.asarray(hand_scores(x)[self.label], dtype="float32")) * 4


def evaluate(root, confirm=False):
    Cube = engine(root)
    from puzzle import color_string, encode_move, sample, replay
    from search import perimeter

    torch.set_num_threads(1)
    cube = Cube("3333")
    tables = CubieTables(cube)
    graph = FrameGraph(cube)
    tails = perimeter(cube)
    excluded = set((HERE / "results/fitting_ids_4d.txt").read_text().split())
    excluded |= benchmark.exclude(root, 4)
    allcases = {}
    for part, n, seed in (("val", 20, 477210), ("test", 64, 123839), ("confirmation", 64, 209453)):
        cases = []
        for length in (6, 8, 10):
            accepted = 0
            for state, word in sample(cube, length, n + 64, seed):
                k = key(state)
                if k in excluded:
                    continue
                excluded.add(k)
                cases.append((state.astype("uint8"), word, length))
                accepted += 1
                if accepted == n:
                    break
            assert accepted == n
        allcases[part] = cases
    score = {
        name: Scorer(graph, name)
        for name in ("3d_graph", "4d_graph", "4d_node", "frame", "bonds", "coherence", "local")
    }
    configs = {}
    for m in ("sum", "square", "max", "stickers", "soft"):
        configs[m] = (m, 0, None, 4)
    for m in score:
        configs[m] = ("square", 1, m, 4)
    for m in ("3d_graph", "4d_graph", "4d_node"):
        for f in (0.35, 0.65):
            configs[f"{m}+pdb{f}"] = ("square", f, m, 4)
    metrics = {}

    def run_suite(part, methods):
        out = HERE / "results" / f"{part}_paths.jsonl"
        summary = {}
        with out.open("w") as writer:
            for method in methods:
                baseline, weight, label, width = configs[method]
                solved = 0
                seconds = 0
                expansions = 0
                by_length = []
                for case, (state, ids, k) in enumerate(allcases[part]):
                    benchmark.LIMIT = k + 2
                    path, expanded, cpu = benchmark.search(
                        cube, tables, score.get(label), tails, state, baseline, weight, width=width
                    )
                    if path is not None:
                        assert (replay(cube, state, path) == cube.solved).all()
                        assert len(path) <= k + 2
                    assert (replay(cube, cube.solved, ids) == state).all()
                    solved += path is not None
                    seconds += cpu
                    expansions += expanded
                    by_length.append(path is not None)
                    word = lambda seq: " ".join(encode_move(cube.moves[i]) for i in seq)
                    print(
                        json.dumps(
                            dict(
                                case=case,
                                walk=k,
                                method=method,
                                start=color_string(state),
                                scramble=word(ids),
                                solution=word(path) if path is not None else None,
                                expanded=expanded,
                                cpu=cpu,
                            )
                        ),
                        file=writer,
                    )
                by_depth = np.array(by_length).reshape(3, -1).sum(1).tolist()
                summary[method] = dict(
                    solved=solved, cpu=seconds, expanded=expansions, by_depth=by_depth
                )
                print(part, method, by_depth, round(seconds, 2), flush=True)
        metrics[part] = summary
        return summary

    val = run_suite("val", configs)

    def winner(candidates):
        return min(candidates, key=lambda m: (-val[m]["solved"], val[m]["cpu"]))

    sym = winner(
        ["sum", "square", "max", "stickers", "soft", "frame", "bonds", "coherence", "local"]
    )
    pair = winner([m for m in configs if m.startswith("4d_graph")])
    zero = winner([m for m in configs if m.startswith("3d_graph")])
    node = winner([m for m in configs if m.startswith("4d_node")])
    pdb = winner(["sum", "square", "max", "soft"])
    hand = winner(["frame", "bonds", "coherence", "local"])
    selected = dict(classical=sym, graph=pair, zero_target=zero, node_only=node, pdb=pdb, hand=hand)
    selection_file = HERE / "results/selection.json"
    selection_file.write_text(json.dumps(selected, indent=2) + "\n")
    effort_ratio = val[pair]["cpu"] / val[sym]["cpu"]
    # Reserve a generous wider classical benchmark, even when Python overhead dominates at width four.
    for width in (16, 64):
        configs[f"{sym}_w{width}"] = (*configs[sym][:3], width)
    tests = list(
        dict.fromkeys(
            [sym, pdb, hand, zero, node, pair, "4d_graph", "3d_graph", f"{sym}_w16", f"{sym}_w64"]
        )
    )
    run_suite("test", tests)
    run_suite(
        "confirmation", list(dict.fromkeys([sym, zero, node, pair, f"{sym}_w16", f"{sym}_w64"]))
    )
    metrics["selected"] = selected
    metrics["validation_cpu_ratio"] = effort_ratio
    (HERE / "results/summary.json").write_text(json.dumps(metrics, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=ROOT)
    evaluate(p.parse_args().repo.resolve())
