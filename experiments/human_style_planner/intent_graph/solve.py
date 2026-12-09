"""Use the trained trigger graph at a classical cross boundary, then return all remaining turns."""

import argparse
import gzip
import joblib
import json
from pathlib import Path
import sys
import numpy as np
import torch

from features import HERE, ROOT, cg, cube, SLOT_SPINS, literal_history, macro_graph
from fit import TriggerChoice, data_arrays
from solve_intent import Solver


class TriggerSolver(Solver):
    def __init__(self, weights, teacher=True):
        super().__init__(ROOT, weights, "distance")
        self.method = "trigger graph"
        self.graph = macro_graph()
        params = json.loads((weights / "direct_summary.json").read_text())["retained"][
            "graph"
        ]
        self.teacher = teacher
        self.models = []
        self.tree = None
        if teacher:
            self.tree = joblib.load(weights / "tree.joblib")
            self.mix = json.loads((weights / "residual_selection.json").read_text())[
                "graph"
            ]["mixture"]
            self.method = "boosted trees with trigger-graph correction"
            for seed in (51, 224):
                cfg = torch.load(
                    weights / (params["members"][0] + ".pt"),
                    map_location="cpu",
                    weights_only=True,
                )["config"]
                net = TriggerChoice(*cfg, self.graph)
                net.load_state_dict(
                    torch.load(
                        weights / f"residual_graph_{seed}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                self.models.append(net.eval())
        for name in [] if teacher else params["members"]:
            ck = torch.load(
                weights / (name + ".pt"), map_location="cpu", weights_only=True
            )
            net = TriggerChoice(*ck["config"], self.graph)
            net.load_state_dict(ck["weights"])
            self.models.append(net.eval())
        self.original_candidates = self.candidates
        self.candidates = self.cached_candidates
        self.cache = {}

    def cached_candidates(self, moves, face):
        key = (tuple(moves), face)
        if key not in self.cache:
            self.cache[key] = self.original_candidates(moves, face)
        return self.cache[key]

    def solve(self, scramble, compare_candidates=False):
        self.cache = {}
        paths = [
            (path, i)
            for i, f in enumerate(cube.FACES)
            for path in self.candidates(scramble, f)
        ]
        cross_turns, i = min(paths, key=lambda z: (len(z[0]), z[1], z[0]))
        self.first_cross_moves = list(cross_turns)
        self.prefix = list(scramble) + self.first_cross_moves
        return super().solve(scramble, compare_candidates)

    @torch.inference_mode()
    def probabilities(self, board, cross, grip):
        mask = np.array([~np.asarray(cube.facts(board, cross)[1])])
        assert np.array_equal(board, cg.apply(cg.GOAL, self.prefix))
        track = literal_history(self.prefix, cross)[None, :, :].astype(int)
        # Historical positions cannot reach back inside the scramble itself.
        start = len(self.prefix) - len(self.first_cross_moves)
        for j, k in enumerate((4, 2, 1)):
            if len(self.first_cross_moves) <= k:
                track[0, :, j] = literal_history(self.prefix[:start], cross)[:, -1]
        poses = track[0, :, -1]
        c, e = poses // 24, poses % 24
        cols = cube.ALIGN[cross][1]
        role = np.stack([np.argsort(cg.GOAL[q][4::9])[cols[grip]] for q in SLOT_SPINS])
        v = self.dist[c, e]
        raw = np.concatenate(
            [
                np.stack([c, e, c, e, c, e], 1),
                role,
                np.repeat(v[:, None], 3, axis=1),
                np.zeros((4, 4)),
            ],
            1,
        ).astype(np.uint8)
        tensors = data_arrays(track, raw[None, :, :], mask, self.graph)
        if self.tree is not None:
            from residual import tree_input
            from classical import scores

            prior = scores(
                self.tree, tree_input(track, raw[None, :, :], mask, self.graph), mask
            )
            logits = torch.tensor(np.log(prior.clip(1e-10)), dtype=torch.float32)
            trained = (
                torch.stack([(logits + n(*tensors)).softmax(1) for n in self.models])
                .mean(0)
                .numpy()
            )
            return ((1 - self.mix) * prior + self.mix * trained)[0]
        return (
            torch.stack([n(*tensors).softmax(1) for n in self.models])
            .mean(0)
            .numpy()[0]
        )


def main(args):
    torch.set_num_threads(1)
    model = TriggerSolver(args.weights, not args.pure)
    tag = "full_solutions" if args.pure else "residual_full_solutions"
    try:
        if args.scramble is not None:
            r = model.solve(list(cube.parse(args.scramble)))
            print(json.dumps(r))
            return
        rows = []
        sys.path.insert(0, str(ROOT / "assessment"))
        from trajectory import BOARD, rollout

        for line in (ROOT / "data/wca_benchmark.jsonl").read_text().splitlines():
            item = json.loads(line)
            p = model.solve(item["scramble_moves"], True)
            assert np.array_equal(
                rollout(item["scramble_moves"], p["moves"])[-1], BOARD.goal_color
            )
            for candidate in p["candidates"]:
                assert np.array_equal(
                    rollout(item["scramble_moves"], candidate["full_moves"])[-1],
                    BOARD.goal_color,
                )
            shortest = min(
                p["candidates"],
                key=lambda q: (len(q["first_macro"]), q["first_macro"], q["slot"]),
            )
            rows.append(
                dict(
                    id=item["id"],
                    scramble=item["scramble_moves"],
                    moves=p["moves"],
                    target=p["target"],
                    cross=p["cross"],
                    first_pair_choices=len(p["candidates"]),
                    shortest_insertion_full=shortest["full_moves"],
                )
            )
        with gzip.open(args.weights / (tag + ".jsonl.gz"), "wt") as f:
            for r in rows:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        stats = dict(
            starts=len(rows),
            verified=len(rows),
            candidate_replays=sum(r["first_pair_choices"] for r in rows),
            mean_turns=float(np.mean([len(r["moves"]) for r in rows])),
            shortest_first_insertion=float(
                np.mean([len(r["shortest_insertion_full"]) for r in rows])
            ),
        )
        (args.weights / (tag + ".json")).write_text(json.dumps(stats, indent=2) + "\n")
        print(stats)
    finally:
        model.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scramble")
    p.add_argument(
        "--pure",
        action="store_true",
        help="Select the standalone GNN without the boosted prior.",
    )
    p.add_argument("--weights", type=Path, default=HERE / "results")
    main(p.parse_args())
