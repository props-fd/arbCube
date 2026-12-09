"""Check rotated full-board, six-piece target, and frozen-input overlap between data splits."""

import argparse
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

GOAL_SPLITS = ("train", "validation", "large", "official")


def keys(rows, width):
    """Encode ordered, fixed-width byte vectors without hash collisions."""
    rows = np.ascontiguousarray(rows, dtype=np.uint8).reshape(-1, width)
    return rows.view(f"V{width}").reshape(-1)


def summarize(mask, optimal):
    return {
        "targets": int(mask.sum()),
        "boards": int(mask.any(1).sum()),
        "boards_all_targets": int(mask.all(1).sum()),
        "optimal_targets": int((mask & optimal).sum()),
    }


def regenerate_encoder_scrambles(cached, seed, from_moves):
    # The generator retains a projected state and discards its move string. Keep all
    # candidate full boards that could have produced a retained state, including repeats.
    rng = np.random.default_rng(seed)
    retained = {bytes(k) for k in keys(cached, 6)}
    generated, representative = set(), []
    while len(generated) < len(cached) + 250:
        seq = rng.integers(0, 18, size=rng.integers(7, 27))
        key = from_moves(seq).astype(np.uint8).tobytes()
        generated.add(key)
        if key in retained:
            representative.append(seq)
    assert retained <= generated
    return representative


def score_decisions(results, split, ids, d, clean, competitions):
    # Pick each architecture's epoch and configuration on validation exactly as in the fit.
    from evaluate_choices import choices, interval

    selected = choices(results, None)
    scores = {
        kind: np.load(results / f"choice-{check}.npz")[split]
        for kind, check in selected.items()
    }
    if not scores:
        return {}, {}
    best = d.min(1)
    output, hits = {}, {}
    for kind, scores_by_goal in scores.items():
        assert scores_by_goal.shape == d.shape
        chosen = d[np.arange(len(ids)), scores_by_goal.argmin(1)]
        hits[kind] = (chosen == best).astype(float)
        output[kind] = {
            name: {
                "n": int(mask.sum()),
                "optimal": int((chosen[mask] == best[mask]).sum()),
                "regret": float((chosen[mask] - best[mask]).mean()),
            }
            for name, mask in [("all", np.ones(len(d), bool)), ("clean", clean)]
            if mask.any()
        }
    contrasts = {}
    for graph in ("tree_typed_graph", "graph"):
        if graph in hits and clean.any():
            contrasts[graph] = {
                name: interval((hits[graph] - h)[clean], competitions[clean])
                for name, h in hits.items()
                if name != graph
            }
    return output, contrasts


def audit(args):
    sys.path[:0] = [str(args.root / name) for name in ("goal_choice", "data", "solver")]
    from cube import MOVES
    from cube_graph import PERMS, statekey
    from goals import FRAMES, GOAL, apply, draw, from_moves, start_rows, states

    np.testing.assert_array_equal(MOVES, PERMS[:18])
    example = apply(GOAL, [0, 3, 7, 10, 14, 16])
    reoriented = [
        np.argsort(GOAL[q][4::9])[example[q]].astype(np.uint8) for q in FRAMES
    ]
    assert {statekey(board) for board in reoriented} == {statekey(example)}
    public = {
        kind: start_rows(args.root / "data" / path)
        for kind, path in [
            ("official", "wca_benchmark.jsonl"),
            ("large", "wca_pretraining.jsonl"),
        ]
    }
    goal, base, projections, inputs, boards, competitions = {}, {}, {}, {}, {}, {}
    result = {
        "split_summary": {},
        "pairwise_goal_splits": {},
        "encoder_overlap": {},
        "clean_test": {},
        "four_piece_train_coverage": {},
    }
    for split in GOAL_SPLITS:
        with np.load(args.cache / f"{split}.npz") as data:
            goal[split] = {k: data[k] for k in ("states", "d", "ids", "competitions")}
            z = goal[split]
            d = z["d"]
            n = len(d)
            assert d.shape == (n, 24) and z["states"].shape == (n, 24, 6)
            assert (d < 255).all()
            inputs[split] = keys(data["x"], 19 * 15).reshape(n, 24)
        pool = (
            public[split]
            if split in public
            else draw(n + 50, 224384 + int(split == "validation"))
        )
        by_id = {row["id"]: row for row in pool}
        moves = [by_id[key]["scramble_moves"] for key in z["ids"]]
        boards[split] = {statekey(apply(GOAL, seq)) for seq in moves}
        np.testing.assert_array_equal(
            np.stack([states(seq) for seq in moves]), z["states"]
        )
        projections[split] = keys(z["states"], 6).reshape(n, 24)
        competitions[split] = set(z["competitions"])
        nties = (d == d.min(1, keepdims=True)).sum(1)
        result["split_summary"][split] = {
            "boards": n,
            "distinct_rotated_boards": len(boards[split]),
            "distinct_ids": len(set(z["ids"])),
            "distinct_groups": len(competitions[split]),
            "distinct_six_piece_projections": len(np.unique(projections[split])),
            "targets": int(d.size),
            "min_distance": int(d.min()),
            "max_distance": int(d.max()),
            "min_best_distance": int(d.min(1).min()),
            "max_best_distance": int(d.min(1).max()),
            "single_optimum": int((nties == 1).sum()),
            "mean_optimal_targets": float(nties.mean()),
            "random_goal_expected_optimal_rate": float(nties.mean() / 24),
        }
    for a, b in combinations(GOAL_SPLITS, 2):
        d = goal[b]["d"]
        optimal = d == d.min(1, keepdims=True)
        result["pairwise_goal_splits"][f"{a}_to_{b}"] = {
            "rotated_full_boards": len(boards[a] & boards[b]),
            "shared_competitions": len(competitions[a] & competitions[b]),
            "shared_ids": len(set(goal[a]["ids"]) & set(goal[b]["ids"])),
            "six_piece_projections": summarize(
                np.isin(projections[b], projections[a]), optimal
            ),
            "identical_285_features": summarize(np.isin(inputs[b], inputs[a]), optimal),
        }
    encoder_boards, encoder_inputs, encoder_states = {}, {}, {}
    for split, seed in [("train", 7712), ("validation", 20108), ("official", None)]:
        with np.load(args.base_cache / f"{split}.npz") as data:
            base[split] = data["s"]
            keep = data["d"] > 0
            x = data["x"][keep]
        encoder_states[split] = keys(base[split][keep], 6)
        encoder_inputs[split] = keys(x, 19 * 15)
        if split == "official":
            seqs = [r["scramble_moves"] for r in public[split]]
            np.testing.assert_array_equal(
                [from_moves(seq) for seq in seqs], base[split]
            )
        else:
            seqs = regenerate_encoder_scrambles(base[split], seed, from_moves)
        encoder_boards[split] = {statekey(apply(GOAL, s)) for s in seqs}
        result["encoder_overlap"][split] = {
            "cached_states": len(base[split]),
            "scored_nonzero_states": int(keep.sum()),
            "source_scramble_candidates": len(seqs),
            "distinct_rotated_source_boards": len(encoder_boards[split]),
            "by_goal_split": {},
        }
        for g in GOAL_SPLITS:
            d = goal[g]["d"]
            optimal = d == d.min(1, keepdims=True)
            result["encoder_overlap"][split]["by_goal_split"][g] = {
                "rotated_full_boards": len(encoder_boards[split] & boards[g]),
                "six_piece_projections": summarize(
                    np.isin(projections[g], encoder_states[split]), optimal
                ),
                "identical_285_features": summarize(
                    np.isin(inputs[g], encoder_inputs[split]), optimal
                ),
            }
    train_features = np.concatenate(
        [
            inputs["train"].ravel(),
            inputs["validation"].ravel(),
            encoder_inputs["train"],
            encoder_inputs["validation"],
        ]
    )
    train_six = np.concatenate(
        [
            projections["train"].ravel(),
            projections["validation"].ravel(),
            encoder_states["train"],
            encoder_states["validation"],
        ]
    )
    four_groups = list(combinations(range(6), 4))
    with np.load(args.base_cache / "train.npz") as data:
        trained = base["train"][data["d"] > 0]
    for g in ("large", "official"):
        z = goal[g]
        d = z["d"].astype(int)
        reused = np.isin(projections[g], train_six) | np.isin(inputs[g], train_features)
        clean = ~reused.any(1)
        metrics, contrasts = (
            score_decisions(args.results, g, z["ids"], d, clean, z["competitions"])
            if args.results
            else ({}, {})
        )
        result["clean_test"][g] = {
            "boards": int(clean.sum()),
            "removed_ids": z["ids"][~clean].tolist(),
            "fitted_or_selected_matches": summarize(
                reused, d == d.min(1, keepdims=True)
            ),
            "metrics": metrics,
            "paired_graph_minus_other_clean": contrasts,
        }
        seen = np.zeros_like(d)
        for group in four_groups:
            ref = keys(trained[:, group], 4)
            seen += np.isin(keys(z["states"][..., group], 4), ref).reshape(d.shape)
        result["four_piece_train_coverage"][g] = {
            "component_matches": int(seen.sum()),
            "total_four_piece_components": int(seen.size * 15),
            "fraction_matching": float(seen.mean() / 15),
            "six_piece_targets_with_all_15_components_observed": int(
                (seen == 15).sum()
            ),
        }
    result["definitions"] = {
        "board": "54 facelet colors canonicalized over 24 physically consistent frame and color relabelings.",
        "encoder_source_board": "All sampled full scrambles producing any retained projected state, including distance-zero cached states; the frozen model only received feature tensors for nonzero states.",
        "six_piece_projection": "Ordered oriented locations of the four cross edges plus both pieces of the selected first pair in the canonical held frame.",
        "identical_285_features": "Exact identical 19-by-15 model input: current and 18 legal successor pattern distance vectors.",
        "four_piece_train_coverage": "Fraction of individual four-piece tuples, within the same one of 15 pattern identities, present in frozen training states. General-purpose pattern lookup tables are shared by design.",
        "clean": "No six-piece target or full 285-entry input on the board appeared in frozen encoder training/validation or goal-model training/validation. Prior evaluation-only panels excluded from mask.",
        "paired_graph_minus_other_clean": "Paired accuracy difference, 2.5th and 97.5th bootstrap percentiles resampling test competitions.",
        "optimal": "All goals tied at the board minimum exact opening distance count as correct. Uniform random accuracy equals the average number of tied minima divided by 24.",
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="human_style_planner root",
    )
    p.add_argument(
        "--cache", required=True, type=Path, help="Generated goal-choice splits"
    )
    p.add_argument(
        "--base-cache", required=True, type=Path, help="Generated frozen-encoder splits"
    )
    p.add_argument(
        "--results",
        type=Path,
        help="Optional goal-choice results for clean-panel accuracy",
    )
    p.add_argument("--out", required=True, type=Path)
    audit(p.parse_args())
