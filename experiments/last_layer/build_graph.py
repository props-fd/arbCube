"""Mine F2L-restoring algorithms from CFOP and enumerate the full 3x3 last layer.

Run from the repo root with python experiments/last_layer/build_graph.py.
A graph edge counts one algorithm, irrespective of its number of face turns.
"""

import argparse
import json
import sys
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np

from upstream import UPSTREAM

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(UPSTREAM))

import itertools

from cube import sim
from data.build_dataset import F2L_STICKERS, replay
from data.parse_cfop import (
    FACE_TURN_INDEX,
    SOLVED,
    iter_solves,
    shard_number,
    shard_paths,
    verify,
)

LAST_LAYER_STATES = 62208  # 4! * 3^3 * 4! * 2^3 / 2 with fixed centers
SHARDS = set(range(10))  # qub3rt trains on 0..9 and validates on 99
IDENTITY = np.arange(54, dtype=np.uint8)


def solve_segments(solve):
    """Yield permutations and spellings between consecutive exact F2L milestones."""
    moves = [FACE_TURN_INDEX[token] for token in solve.moves]
    states = replay(solve.scramble, moves)
    stops = np.flatnonzero((states[:, F2L_STICKERS] == SOLVED[F2L_STICKERS]).all(axis=1))
    for left, right in itertools.pairwise(stops):
        words = tuple(solve.moves[left:right])
        perm = sim.alg_perm(words, 3).astype(np.uint8)
        if not np.array_equal(perm[F2L_STICKERS], IDENTITY[F2L_STICKERS]):
            raise AssertionError(f"Candidate moves lower-layer stickers: {words}")
        if not np.array_equal(perm, IDENTITY):
            yield perm.tobytes(), words


def mine(raw_dir, per_shard):
    """Extract nonidentity segments between consecutive exact F2L milestone states."""
    spellings = defaultdict(Counter)
    checked = Counter()
    segments = 0
    ids = []
    for solve in iter_solves(raw_dir, shards=SHARDS, limit_per_shard=per_shard):
        if not all(verify(solve)):
            raise ValueError(f"CFOP replay failed for solve {solve.solve_id}")
        ids.append(solve.solve_id)
        checked[solve.shard] += 1
        for key, words in solve_segments(solve):
            spellings[key][words] += 1
            segments += 1
    if set(checked) != SHARDS or min(checked.values()) != per_shard:
        raise ValueError(f"Expected {per_shard} solves from each training shard, found {checked}")
    sources = [
        {
            "file": p.name,
            "rows_mined": checked[shard_number(p)],
            "file_sha256": sha256(p.read_bytes()).hexdigest(),
        }
        for p in shard_paths(raw_dir)
        if shard_number(p) in SHARDS
    ]
    return spellings, {
        "dataset": "antbob/rubiks-cube-cfop-solutions v1",
        "creator": "https://github.com/antbob/qub3rt",
        "selection": f"First {per_shard} records of each training shard 0..9. Shard 99 excluded.",
        "sources": sources,
        "verified_solves": len(ids),
        "source_id_sha256": sha256(np.array(ids, dtype="<i8").tobytes()).hexdigest(),
        "nonidentity_milestone_segments": segments,
        "unique_permutations_observed": len(spellings),
    }


def inverse(key):
    """Return the inverse of a serialized gather permutation."""
    return np.argsort(np.frombuffer(key, dtype=np.uint8)).astype(np.uint8).tobytes()


def library(spellings, pair_count):
    """Rank inverse pairs by joint frequency and retain explicit inverse moves."""
    actions = {}
    counts = {key: sum(variants.values()) for key, variants in spellings.items()}
    for token in ("U", "U'", "U2"):
        actions[sim.alg_perm(token, 3).astype(np.uint8).tobytes()] = (token,)
    pairs = {tuple(sorted({key, inverse(key)})) for key in counts if key not in actions}
    ranked = sorted(pairs, key=lambda pair: (-sum(counts.get(k, 0) for k in pair), pair))
    if len(ranked) < pair_count:
        raise ValueError("Too few observed transformations for requested library size")
    for pair in ranked[:pair_count]:
        key = max(pair, key=lambda k: counts.get(k, 0))
        alg = min(spellings[key], key=lambda s: (-spellings[key][s], len(s), s))
        actions[key] = alg
        if inverse(key) != key:
            actions[inverse(key)] = tuple(sim.invert_alg(alg))
    metadata = []
    for key, alg in actions.items():
        metadata.append(
            {
                "algorithm": " ".join(alg),
                "face_turns": len(alg),
                "permutation_occurrences": counts.get(key, 0),
                "exact_spelling_occurrences": spellings.get(key, {}).get(alg, 0),
                "inverse_action": list(actions).index(inverse(key)),
            }
        )
    return np.stack([np.frombuffer(k, dtype=np.uint8) for k in actions]), metadata


def enumerate_graph(perms, solved=SOLVED, max_states=LAST_LAYER_STATES):
    """BFS in batches. Dict keys are exact sticker bytes, so no lossy state hashes are used."""
    table = {solved.tobytes(): 0}
    rows = [solved.tobytes()]
    children = np.empty((max_states, len(perms)), dtype=np.int32)
    start = 0
    while start < len(rows):
        stop = min(start + 256, len(rows))
        states = np.frombuffer(b"".join(rows[start:stop]), dtype=np.uint8).reshape(-1, len(solved))
        successors = states[:, perms].reshape(-1, len(solved))
        for slot, state in enumerate(successors):
            key = state.tobytes()
            idx = table.get(key)
            if idx is None:
                idx = table[key] = len(rows)
                if idx >= max_states:
                    raise AssertionError("Library exceeded the expected state count")
                rows.append(key)
            children[start + slot // len(perms), slot % len(perms)] = idx
        start = stop
    return np.frombuffer(b"".join(rows), dtype=np.uint8).reshape(-1, len(solved)), children[: len(rows)]


def distances(children, goals):
    """Multi-source BFS on an inverse-closed graph gives exact distances to any goal."""
    depth = np.full(len(children), -1, dtype=np.int16)
    frontier = np.flatnonzero(goals)
    depth[frontier] = 0
    while len(frontier):
        candidates = np.unique(children[frontier])
        new = candidates[depth[candidates] < 0]
        depth[new] = 1 + depth[frontier[0]]
        frontier = new
    if (depth < 0).any():
        raise ValueError("Unreachable goal")
    return depth


def prefix_ablation(children, actions):
    """Connected component and its diameter from identity as ranked inverse pairs are added.

    In this Cayley graph, transitivity makes eccentricity at identity equal component diameter.
    """
    experiments = []
    pair_count = 0
    for index, action in enumerate(actions):
        if index < 2 or action["inverse_action"] > index:
            continue
        pair_count += int(index > 2)
        reach = np.zeros(len(children), dtype=bool)
        frontier = np.array([0])
        profile = []
        while len(frontier):
            reach[frontier] = True
            profile.append(len(frontier))
            candidates = np.unique(children[frontier, : index + 1])
            frontier = candidates[~reach[candidates]]
        experiments.append(
            {
                "inverse_pairs_beyond_U": pair_count,
                "actions": index + 1,
                "reachable_from_solved": sum(profile),
                "diameter_in_reachable_component": len(profile) - 1,
            }
        )
    return experiments


def projected_distance(states, children, positions, expected_count):
    """Find distance to a solved subset, and verify it depends only on that projection."""
    projected = np.ascontiguousarray(states[:, positions])
    codes = projected.view(np.dtype((np.void, projected.shape[1]))).ravel()
    _, first, classes = np.unique(codes, return_index=True, return_inverse=True)
    # A macro induces the same projected transition for every representative.
    transitions = classes[children[first]]
    if len(first) != expected_count or not np.array_equal(transitions[classes], classes[children]):
        raise AssertionError("Inconsistent pattern database projection")
    abstract = distances(transitions, np.arange(len(first)) == classes[0])
    return abstract[classes]


def build(raw_dir, per_shard, min_pairs):
    spellings, report = mine(raw_dir, per_shard)
    attempts = []
    for pair_count in range(min_pairs, len(spellings) + 1):
        perms, actions = library(spellings, pair_count)
        states, children = enumerate_graph(perms)
        attempts.append({"inverse_pairs_beyond_U": pair_count, "states_reached": len(states)})
        if len(states) == LAST_LAYER_STATES:
            break
    else:
        raise ValueError("Mined algorithms cannot generate the full last layer")
    dist = distances(children, np.arange(len(states)) == 0)
    pos, _ = sim.sticker_positions(3)
    piece_size = (pos != 0).sum(axis=1)
    top = pos[:, 1] == 2
    corners = projected_distance(states, children, top & (piece_size == 3), 648)
    edges = projected_distance(states, children, top & (piece_size == 2), 192)
    ids = np.arange(len(states))
    for action, meta in enumerate(actions):
        if not np.array_equal(children[children[:, action], meta["inverse_action"]], ids):
            raise AssertionError("Action and its inverse fail to restore the state")
    if np.any(np.maximum(corners, edges) > dist):
        raise AssertionError("Projection distance exceeded full distance")
    report.update(
        {
            "method": "Between consecutive F2L-solved checkpoints, group equivalent nonidentity sticker permutations; reserve U/U'/U2, rank remaining inverse pairs by aggregate observed frequency. Use the most frequent spelling of the more common direction, synthesize the inverse; increase pair budget only if needed to span the full subgroup.",
            "coverage_attempts": attempts,
            "library_prefix_ablation": prefix_ablation(children, actions),
            "actions": actions,
            "number_of_states": len(states),
            "number_of_actions": len(actions),
            "diameter_macro_steps": int(dist.max()),
            "distance_histogram": np.bincount(dist).tolist(),
            "corner_projection_states": 648,
            "edge_projection_states": 192,
            "selected_permutation_occurrences": sum(a["permutation_occurrences"] for a in actions),
        }
    )
    cache_file = HERE / "cache" / "graph.npz"
    cache_file.parent.mkdir(exist_ok=True)
    temporary = cache_file.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary,
        states=states,
        children=children,
        distance=dist,
        corner_distance=corners,
        edge_distance=edges,
        names=np.array([a["algorithm"] for a in actions]),
    )
    temporary.replace(cache_file)
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    (results / "macro_library.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{len(states)} states, {len(actions)} actions, diameter {dist.max()}; {cache_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw/cfop-v1")
    parser.add_argument("--per-shard", type=int, default=200)
    parser.add_argument("--pairs", type=int, default=8)
    args = parser.parse_args()
    if min(args.per_shard, args.pairs) < 1:
        parser.error("--per-shard and --pairs must be positive")
    build(args.raw_dir, args.per_shard, args.pairs)
