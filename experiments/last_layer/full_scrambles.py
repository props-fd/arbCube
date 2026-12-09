"""Compare a primitive-turn solver and a last-layer handoff on identical full scrambles."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from evaluate import HERE, astar
from upstream import UPSTREAM
from cube import sim
from data.build_dataset import F2L_STICKERS, all_solve_ids, assign_splits
from data.parse_cfop import (
    FACE_TURNS,
    SOLVED,
    iter_records,
    parse_state,
    shard_number,
    shard_paths,
    solve_id,
)
from models.gnn import OneHotMLP
from search.beam import MOVE_PERMS


@torch.inference_mode()
def beam(start, policy, goal_indices, width, max_depth):
    """Fixed-width beam over primitive turns. Check all legal generated children for the goal."""
    frontier = start[None]
    paths = [()]
    scores = np.zeros(1)
    seen = {start.tobytes()}
    expanded = 0
    for _ in range(max_depth):
        expanded += len(paths)
        logp = torch.log_softmax(policy(torch.from_numpy(frontier)), dim=1).numpy()
        values = scores[:, None] + logp
        if paths[0]:
            for i, path in enumerate(paths):
                face = path[-1] // 3
                values[i, 3 * face : 3 * face + 3] = -np.inf
        states = frontier[:, MOVE_PERMS].reshape(-1, 54)
        values = values.ravel()
        goals = (states[:, goal_indices] == SOLVED[goal_indices]).all(1) & np.isfinite(values)
        if goals.any():
            k = int(np.argmax(np.where(goals, values, -np.inf)))
            return paths[k // 18] + (k % 18,), states[k], expanded
        kept = []
        for k in np.argsort(-values, kind="stable"):
            if not np.isfinite(values[k]):
                break
            key = states[k].tobytes()
            if key not in seen:
                seen.add(key)
                kept.append(int(k))
                if len(kept) == width:
                    break
        if not kept:
            break
        frontier, scores = states[kept], values[kept]
        paths = [paths[k // 18] + (k % 18,) for k in kept]
    return None, None, expanded


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=HERE.parents[1] / "data/raw/cfop-v1")
    parser.add_argument("--upstream", type=Path, default=UPSTREAM)
    parser.add_argument("--starts", type=int, default=256)
    parser.add_argument("--width", type=int, default=16)
    parser.add_argument("--max-depth", type=int, default=120)
    args = parser.parse_args()
    torch.set_num_threads(1)
    ids = all_solve_ids(args.raw_dir, set(range(10)) | {99})
    split = assign_splits(ids)
    eligible = sorted(
        i for i in ids if split[i] == "test" and (i // 1000000 == 99 or i % 1000000 >= 200)
    )
    chosen = set(np.random.default_rng(4023).choice(eligible, size=args.starts, replace=False))
    starts = {}
    for shard in shard_paths(args.raw_dir):
        for index, (_, fields, _) in enumerate(iter_records(shard)):
            key = solve_id(shard_number(shard), index)
            if key in chosen:
                starts[key] = parse_state(fields)
    model = OneHotMLP().eval()
    checkpoint = args.upstream / "results/models/mlp.pt"
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    with np.load(HERE / "cache/graph.npz") as graph:
        states, children, names = graph["states"], graph["children"], graph["names"]
        lower = np.maximum(graph["corner_distance"], graph["edge_distance"])
        true = graph["distance"]
    pred = np.load(HERE / "cache/predictions.npz")["gnn_0"]
    pred[0] = -np.inf
    lookup = {s.tobytes(): i for i, s in enumerate(states)}
    assert len(starts) == args.starts
    columns = [
        "solve_id",
        "mode",
        "solved",
        "primitive_parent_expansions",
        "macro_parent_expansions",
        "primitive_prefix_turns",
        "total_face_turns",
        "solution",
    ]
    # An offline HTM-optimal table is affordable for this finite subgroup.
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import dijkstra

    weights = np.array([len(name.split()) for name in names])
    indptr = np.arange(0, children.size + 1, len(names))
    cost_graph = csr_matrix(
        (np.tile(weights, len(states)), children.flatten(), indptr),
        shape=(len(states), len(states)),
    )
    weighted = dijkstra(cost_graph, indices=0).astype(int)
    next_action = np.argmin(weighted[children] + weights, axis=1)
    assert np.array_equal((weighted[children] + weights).min(1)[1:], weighted[1:])
    rows = []
    for idx, state in starts.items():
        for mode, target in [("primitive", np.arange(54)), ("handoff", F2L_STICKERS)]:
            prefix, hit, expanded = beam(state, model, target, args.width, args.max_depth)
            tokens = None if prefix is None else [FACE_TURNS[a] for a in prefix]
            macro_expanded = 0
            if tokens is not None and mode == "handoff":
                entry = lookup[hit.tobytes()]
                suffix, macro_expanded = astar(entry, children, lower, pred)
                assert len(suffix) == true[entry]
                for a in suffix:
                    tokens.extend(names[a].split())
            if tokens is not None and not np.array_equal(sim.apply_alg(state, tokens), SOLVED):
                raise AssertionError(idx)
            rows.append(
                [
                    idx,
                    mode,
                    int(tokens is not None),
                    expanded,
                    macro_expanded,
                    len(prefix) if prefix is not None else None,
                    len(tokens) if tokens is not None else None,
                    " ".join(tokens or []),
                ]
            )
            if mode == "handoff":
                table_tokens = None if prefix is None else [FACE_TURNS[a] for a in prefix]
                if table_tokens is not None:
                    node = lookup[hit.tobytes()]
                    while node:
                        action = next_action[node]
                        table_tokens.extend(names[action].split())
                        node = children[node, action]
                    assert np.array_equal(sim.apply_alg(state, table_tokens), SOLVED)
                rows.append(
                    [
                        idx,
                        "table",
                        int(table_tokens is not None),
                        expanded,
                        0,
                        len(prefix) if prefix is not None else None,
                        len(table_tokens) if table_tokens is not None else None,
                        " ".join(table_tokens or []),
                    ]
                )
    out = HERE / "results"
    with (out / "full_scrambles.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows)
    stats = {
        "seed": 4023,
        "starts": args.starts,
        "width": args.width,
        "primitive_depth_cap": args.max_depth,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    }
    # A primitive expansion scores 18 moves; a macro expansion examines all library moves.
    # Match candidate and output-length ceilings; individual candidates differ in compute cost.
    for mode in ("primitive", "handoff", "table"):
        current = [r for r in rows if r[1] == mode]
        solved = [r for r in current if r[2]]
        stats[mode] = {
            "solved": len(solved),
            "avg_face_turns_on_solved": np.mean([r[6] for r in solved]),
            "mean_primitive_expansions": np.mean([r[3] for r in current]),
            "mean_macro_expansions": np.mean([r[4] for r in current]),
            "within_equal_candidate_and_length_caps": sum(
                1
                for r in solved
                if r[6] <= args.max_depth
                and 18 * r[3] + len(names) * r[4] <= args.width * args.max_depth * 18
            ),
        }
    pairs = np.array([r[2] for r in rows]).reshape(-1, 3)
    both = (pairs == 1).all(1)
    stats.update(
        primitive_only=int((pairs[:, 0] > pairs[:, 1]).sum()),
        handoff_only=int((pairs[:, 0] < pairs[:, 1]).sum()),
        both=int(both.sum()),
    )
    for j, mode in enumerate(("primitive", "handoff", "table")):
        stats[mode]["avg_face_turns_on_common_solves"] = np.mean(
            [r[6] for r, good in zip(rows[j::3], both) if good]
        )
    capped = np.array(
        [
            bool(
                r[2]
                and r[6] <= args.max_depth
                and 18 * r[3] + len(names) * r[4] <= args.width * args.max_depth * 18
            )
            for r in rows
        ]
    ).reshape(-1, 3)
    for j, mode in enumerate(("handoff", "table"), 1):
        diffs = capped[:, j].astype(int) - capped[:, 0]
        boot = (
            np.random.default_rng(810).choice(diffs, size=(4000, len(diffs)), replace=True).mean(1)
        )
        stats[mode]["capped_paired_delta_ci95_vs_primitive"] = np.quantile(
            boot, [0.025, 0.975]
        ).tolist()
        stats[mode]["capped_wins_losses_vs_primitive"] = [
            int((diffs == 1).sum()),
            int((diffs == -1).sum()),
        ]
    (out / "full_scrambles.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
