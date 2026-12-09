"""Frozen 3D graph policy with optional exact two-turn finishes in 3D, 4D and 5D."""

import argparse
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

import numpy as np
import torch

from puzzle import (
    DEFAULT_ARCHIVE,
    HERE,
    color_string,
    encode_move,
    load_engine,
    replay,
    sample,
    witnesses,
)


def perimeter(cube):
    """Exact shortest suffix to solved for all states within two turns."""
    goal = cube.solved.astype(np.uint8)
    tail = {goal.tobytes(): ()}
    fringe = [(goal, ())]
    for _ in range(2):
        new = []
        for state, path in fringe:
            for action, nxt in enumerate(state[cube.gather]):
                key = nxt.tobytes()
                if key not in tail:
                    suffix = (int(cube.inv[action]),) + path
                    tail[key] = suffix
                    new.append((nxt, suffix))
        fringe = new
    return tail


class Policies:
    def __init__(self, cube, archive):
        from gnn import Graph, GNN

        self.graph = Graph(cube, "cpu")
        self.model = GNN()
        self.model.add_puzzle("333")
        with zipfile.ZipFile(archive) as z:
            weights = z.read("cubetransfer/out_slot/gnn_333.pt")
        self.digest = hashlib.sha256(weights).hexdigest()
        self.model.load_state_dict(
            torch.load(io.BytesIO(weights), map_location="cpu", weights_only=True)
        )
        self.model.eval()

    @torch.inference_mode()
    def logits(self, states, policy):
        """The archived move incidence matrix has contiguous, disjoint, equal-width blocks.
        Reduce those blocks by mean directly to avoid a large dense matrix product in 5D.
        """
        g, model = self.graph, self.model
        s = torch.from_numpy(states).long()
        if policy == "stickers":
            return (s[:, None, :] == g.solved[g.P]).sum(-1).float()
        x, home, delta = g.features(s)
        h = model.inp(x)
        for layer in model.layers:
            h = layer(h, g.A_static, home)
        pair = (
            model.psi_src(h).index_select(1, g.ps)
            + model.psi_dst(h).index_select(1, g.pd)
            + model.psi_pair(delta)
        ).relu()
        pooled = pair.reshape(len(s), g.cube.M, -1, pair.shape[-1]).mean(2)
        return model.pol(
            torch.cat((model.psi_out(pooled), g.move_feat.expand(len(s), -1, -1)), dim=-1)
        ).squeeze(-1)

    @torch.inference_mode()
    def check(self, states):
        g = self.graph
        if not torch.equal(g.pm, torch.arange(g.cube.M).repeat_interleave(len(g.pm) // g.cube.M)):
            raise ValueError("unexpected incidence order")
        raw = self.model(g, torch.from_numpy(states).long())[1]
        fast = self.logits(states, "gnn")
        torch.testing.assert_close(fast, raw, atol=2e-4, rtol=2e-5)
        return (raw - fast).abs().max().item()


def beam(cube, start, policies, scorer, tails, cap, width=4):
    """Search the same beam for both methods; each finishes at its first eligible frontier.

    Keep a deterministic top-width with cumulative log-probability and the archive's
    canonical move mask. The exact two-turn table touches only retained frontier states.
    """
    states = start.astype(np.uint8)[None]
    logp = np.zeros(1)
    moves = [()]
    last = np.array([cube.M])
    plain = hybrid = None
    expanded = 0
    for depth in range(cap + 1):
        for i, s in enumerate(states):
            suffix = tails.get(s.tobytes())
            if hybrid is None and suffix is not None and depth + len(suffix) <= cap:
                hybrid = (moves[i] + suffix, expanded, len(suffix))
            if plain is None and cube.is_solved(s):
                plain = (moves[i], expanded, 0)
        if plain is not None or depth == cap:
            break
        step = policies.logits(states, scorer).log_softmax(-1).numpy()
        scores = np.where(cube.allowed[last], logp[:, None] + step, -np.inf).ravel()
        best = np.argsort(-scores, kind="stable")[:width]
        parent, last = np.divmod(best, cube.M)
        states = np.take_along_axis(states[parent], cube.gather[last], axis=1)
        moves = [moves[i] + (int(j),) for i, j in zip(parent, last)]
        logp = scores[best]
        expanded += len(step)
    return plain, hybrid, expanded


def pack(cube, state, found, expansions):
    if found is None:
        return {"solution": None, "expanded": expansions}
    moves, expanded, suffix = found
    if not cube.is_solved(replay(cube, state, moves)):
        raise AssertionError("forward permutation replay failed")
    return {
        "solution": " ".join(encode_move(cube.moves[i]) for i in moves),
        "length": len(moves),
        "expanded": expanded,
        "table_suffix_turns": suffix,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    ap.add_argument("--count", type=int, default=48)
    ap.add_argument("--output", type=Path, default=HERE / "results")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    Cube = load_engine(args.archive)
    torch.set_num_threads(1)
    with (args.output / "paths.jsonl").open("w") as f:
        metadata = {}
        for d in (3, 4, 5):
            cube = Cube("3" * d)
            p = Policies(cube, args.archive)
            tails = perimeter(cube)
            metadata[d] = dict(
                legal_actions=cube.M,
                stickers=len(cube.pos),
                slots=len(cube.slots),
                table_size=len(tails),
                weights=p.digest,
                torch=str(torch.__version__),
                numpy=np.__version__,
            )
            for depth in (4, 6, 8, 20, 80):
                # Deep endpoints also go to an independent constructive reference solver.
                deep = depth >= 20
                cases = list(
                    sample(cube, depth, 8 if deep else args.count, 731905 if deep else 513280)
                )
                bound = min(12, depth + 2)
                metadata[d]["max_logit_error"] = max(
                    metadata[d].get("max_logit_error", 0),
                    p.check(np.stack([s for s, _ in cases[:2]])),
                )
                t = time.perf_counter()
                totals = [0] * 4
                for s, word in cases:
                    if not np.array_equal(replay(cube, cube.solved, word), s):
                        raise AssertionError("scramble replay failed")
                    row = dict(
                        dimension=d,
                        walk_length=depth,
                        cap=bound,
                        width=4,
                        start=color_string(s),
                        scramble=" ".join(encode_move(cube.moves[i]) for i in word),
                        misplaced_by_color_axis=witnesses(cube, s),
                        methods={},
                    )
                    for k, scorer in enumerate(("gnn", "stickers")):
                        a, b, n = beam(cube, s, p, scorer, tails, bound)
                        for j, found in enumerate((a, b)):
                            name = scorer + ("_perimeter" if j else "")
                            row["methods"][name] = pack(cube, s, found, n)
                            totals[2 * k + j] += int(found is not None)
                    f.write(json.dumps(row) + "\n")
                f.flush()
                print(d, depth, len(cases), totals, round(time.perf_counter() - t, 2), flush=True)
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")


if __name__ == "__main__":
    main()
