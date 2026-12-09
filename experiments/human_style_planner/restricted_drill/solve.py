"""Solve a U/R scramble under a chosen command grammar and replay the complete solution."""

import argparse
import ctypes as C
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
NAMES = ("U", "U2", "U'", "R", "R2", "R'")
GRAMMARS = {"quarter": 0, "u-half": 1, "r-half": 2, "both": 3}


def allowed(g, move):
    return move % 3 != 1 or bool(g & (1 << (move // 3)))


def parse_scramble(text):
    out = []
    for tok in text.split():
        if tok not in NAMES:
            raise ValueError(
                f"Invalid move {tok!r}. Use space-separated U, U2, U', R, R2, or R'."
            )
        out.append(NAMES.index(tok))
    return out


def solve(scramble, grammar, root=HERE.parent, results=HERE / "results"):
    from prepare import lib, transitions, KEY, UINT
    from hybrid_plan import bridge, Observations, plan
    from evaluate import load_models
    import torch

    if grammar not in GRAMMARS:
        raise ValueError("Unknown grammar")
    raw = parse_scramble(scramble)
    g = GRAMMARS[grammar]
    sys.path.insert(0, str(root / "solver"))
    from cube import GOAL, apply

    stickers = apply(GOAL, raw)
    moves = []
    beam_expanded = 0
    exact_expanded = 0
    minimum = None
    if np.array_equal(stickers, GOAL):
        source = "already_solved"
        minimum = 0
    else:
        torch.set_num_threads(2)
        bank = lib(root)
        bank.next_board.argtypes = [C.c_uint64, C.c_int]
        bank.next_board.restype = C.c_uint64
        bank.visited_observations.argtypes = [KEY, UINT, C.c_int, UINT]
        bank.successors.argtypes = [KEY, C.c_int, KEY]
        bank.known_distance.argtypes = [C.c_uint64, C.c_int]
        bank.exact_fallback.argtypes = [
            C.c_uint64,
            C.c_int,
            C.c_int,
            UINT,
            C.POINTER(C.c_uint64),
        ]
        _, pieces = transitions(root)
        goal = sum(int(p) << (5 * i) for i, p in enumerate(pieces))
        board = goal
        for turn in raw:
            board = bank.next_board(board, turn)
        tables = bridge(bank, goal, 4)
        if board in tables[g]:
            source = "exact_endgame"
            moves = list(tables[g][board])
            minimum = len(moves)
        else:
            selection = json.loads((results / "beam_selection.json").read_text())[
                "selection"
            ]["graph"]
            frozen = json.loads((results / "frozen.json").read_text())
            models = load_models(results, {"graph": frozen["graph"]})
            obs = Observations(bank, {k: models[k] for k in ("classical", "graph")})
            paths, expanded = plan(
                obs,
                tables,
                "graph",
                [board],
                [g],
                selection["gate"],
                selection["weight"],
            )
            beam_expanded = int(expanded[0])
            known = bank.known_distance(board, g)
            if paths[0] is not None:
                moves = list(paths[0])
                source = "graph_assisted_beam"
                if known >= 0:
                    minimum = known
            else:
                upper = sum(1 if allowed(g, m) else 2 for m in raw)
                buf = np.empty(upper + 1, np.uint8)
                expanded = C.c_uint64()
                n = bank.exact_fallback(board, g, upper, buf, C.byref(expanded))
                if n < 0:
                    raise RuntimeError(
                        "Exact search did not recover a path within the inverse-scramble bound."
                    )
                moves = buf[:n].astype(int).tolist()
                minimum = n
                exact_expanded = expanded.value
                source = (
                    "exact_fallback_table" if known >= 0 else "exact_fallback_search"
                )
    if not all(allowed(g, m) for m in moves) or not np.array_equal(
        apply(stickers, moves), GOAL
    ):
        raise RuntimeError(
            "Returned route failed independent 54-sticker or grammar verification."
        )
    return {
        "scramble": " ".join(NAMES[i] for i in raw),
        "grammar": grammar,
        "legal_commands": [NAMES[i] for i in range(6) if allowed(g, i)],
        "solution": " ".join(NAMES[i] for i in moves),
        "commands": len(moves),
        "method": source,
        "shortest": None if minimum is None else len(moves) == minimum,
        "exact_distance": minimum,
        "beam_expanded": beam_expanded,
        "fallback_expanded": exact_expanded,
        "verified_all_54_stickers": True,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "scramble",
        help="Quoted, space-separated U/R moves from the solved cube; an empty string is already solved.",
    )
    p.add_argument(
        "--grammar",
        choices=GRAMMARS,
        default="both",
        help="Allowed single-command half turns: quarter (neither), u-half, r-half or both.",
    )
    p.add_argument(
        "--root",
        type=Path,
        default=HERE.parent,
        help="Human-style planner directory containing solver/cube.py.",
    )
    p.add_argument("--results", type=Path, default=HERE / "results")
    a = p.parse_args()
    try:
        parse_scramble(a.scramble)
        print(json.dumps(solve(a.scramble, a.grammar, a.root, a.results), indent=2))
    except ValueError as exc:
        p.error(str(exc))
