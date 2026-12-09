"""Solve a 3x3 last-layer scramble with the trained macro ranker and A*.

The first two layers must be solved after applying the scramble to a solved
cube. Give standard outer face turns separated by spaces. The primary search
bound comes from two small pattern databases generated at startup. The
checkpoint orders states with equal A* priorities.
"""

import argparse
import hashlib
import json

import numpy as np
import torch

from build_graph import HERE, SOLVED, F2L_STICKERS, distances, enumerate_graph, sim
from data.parse_cfop import FACE_TURN_INDEX
from evaluate import astar
from rank import ProfileValue, profile_rows
from train import cubie_features


class Projection:
    """Generate one cubie-type pattern database directly on its projected stickers."""

    def __init__(self, positions, perms, count):
        self.positions = np.flatnonzero(positions)
        sources = perms[:, self.positions]
        local = np.searchsorted(self.positions, sources)
        if not np.array_equal(self.positions[local], sources):
            raise ValueError("a macro changes the projected sticker set")
        self.states, self.children = enumerate_graph(local, SOLVED[self.positions], count)
        if len(self.states) != count:
            raise ValueError(f"incomplete pattern database ({len(self.states)} of {count})")
        self.distance = distances(self.children, np.arange(count) == 0)
        self.ids = {s.tobytes(): i for i, s in enumerate(self.states)}

    def identify(self, state):
        return self.ids[state[self.positions].tobytes()]


class SearchSpace:
    """A lazy joint graph over corner and edge coordinates. Goal coordinates both equal zero."""

    def __init__(self, names, use_rank=True):
        self.use_rank = use_rank
        perms = np.stack([sim.alg_perm(name, 3) for name in names])
        positions, _ = sim.sticker_positions(3)
        top = positions[:, 1] == 2
        cubie_size = (positions != 0).sum(axis=1)
        self.corners = Projection(top & (cubie_size == 3), perms, 648)
        self.edges = Projection(top & (cubie_size == 2), perms, 192)
        self.width = len(self.edges.states)
        self.lower, self.ranks = {0: 0}, {0: -np.inf}
        model_dir = HERE / "model"
        metadata = json.loads((model_dir / "rank_0.json").read_text())
        if (
            hashlib.sha256("\n".join(names).encode()).hexdigest()
            != metadata["ordered_action_sha256"]
        ):
            raise ValueError("macro ordering differs from the ranker checkpoint")
        self.model = ProfileValue(3 * len(names) + 3, graph=True).eval()
        checkpoint = model_dir / "rank_0.pt"
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != metadata["checkpoint_sha256"]:
            raise ValueError("checkpoint digest differs from stored model metadata")
        weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
        self.model.load_state_dict(weights)
        self.scale, self.offset = metadata["calibration"]

    def start_id(self, state):
        node = self.corners.identify(state) * self.width + self.edges.identify(state)
        self.score([node])
        return node

    def __getitem__(self, node):
        c, e = divmod(node, self.width)
        children = self.corners.children[c] * self.width + self.edges.children[e]
        self.score(children)
        return children

    @torch.inference_mode()
    def score(self, nodes):
        fresh = np.array([n for n in dict.fromkeys(nodes) if n not in self.ranks], dtype=int)
        if not len(fresh):
            return
        c, e = np.divmod(fresh, self.width)
        corner, edge = self.corners, self.edges
        current = np.column_stack((corner.distance[c], edge.distance[e]))
        following = np.stack(
            (corner.distance[corner.children[c]], edge.distance[edge.children[e]]), axis=2
        )
        if not self.use_rank:
            bound = 1 + following.max(axis=2).min(axis=1)
            self.lower.update(zip(fresh, bound))
            self.ranks.update(zip(fresh, bound))
            return
        states = np.tile(SOLVED, (len(fresh), 1))
        states[:, corner.positions] = corner.states[c]
        states[:, edge.positions] = edge.states[e]
        context, bound = profile_rows(current, following, fresh == 0)
        ranks = self.model(cubie_features(states), context).numpy() * self.scale + self.offset
        self.lower.update(zip(fresh, bound))
        self.ranks.update(zip(fresh, ranks))


def solve(scramble):
    tokens = scramble.split()
    if any(token not in FACE_TURN_INDEX for token in tokens):
        raise ValueError("use outer face turns (e.g. R, U', F2), separated by spaces")
    state = sim.apply_alg(SOLVED, tokens)
    if not np.array_equal(state[F2L_STICKERS], SOLVED[F2L_STICKERS]):
        raise ValueError("the scramble must leave the first two layers solved")
    library = json.loads((HERE / "results/macro_library.json").read_text())
    names = [a["algorithm"] for a in library["actions"]]
    space = SearchSpace(names)
    actions, expanded = astar(space.start_id(state), space, space.lower, space.ranks)
    macros = [names[i] for i in actions]
    if not np.array_equal(sim.apply_alg(state, " ".join(macros)), SOLVED):
        raise AssertionError("solution failed replay")
    return macros, expanded


DEFAULT = "R U B U' B' R' U L F U F' U' L'"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scramble", default=DEFAULT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    try:
        path, expanded = solve(args.scramble)
    except ValueError as exc:
        parser.error(str(exc))
    print(f"Scramble   {args.scramble or '(solved)'}")
    for i, action in enumerate(path, 1):
        print(f"Macro {i:>2}   {action}")
    turns = sum(len(action.split()) for action in path)
    counts = [(len(path), "macro"), (turns, "face turn"), (expanded, "expanded state")]
    print(
        ", ".join(f"{n} {label}{'s' if n != 1 else ''}" for n, label in counts) + ". Replay solved."
    )
