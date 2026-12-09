"""Paired full-solution search on held-out four-dimensional cube configurations."""

import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from geometry.puzzle import Cube
from models.scorer import load_weights, score


PILOT_LENGTHS = [4, 6, 8, 10, 12, 14]
BUDGETS = [32, 256, 1024]
SEEDS = [11, 29, 47]
WIDTH = 3
RESULTS = HERE / "results"


def digest(state):
    return hashlib.sha256(np.asarray(state, dtype=np.uint8).tobytes()).hexdigest()


def build_goal(cube):
    """Map positions within two turns of solved to an exact return word."""
    table = {cube.solved.tobytes(): ()}
    for a, first in enumerate(cube.solved[cube.gather]):
        table[first.tobytes()] = (int(cube.inv[a]),)
    for a, first in enumerate(cube.solved[cube.gather]):
        for b, second in enumerate(first[cube.gather]):
            table.setdefault(second.tobytes(), (int(cube.inv[b]), int(cube.inv[a])))
    return table


def apply_forward(cube, state, word):
    """Use forward sticker destinations, separate from search's inverse gathers."""
    out = state.copy()
    for action in word:
        out[cube.perm[action]] = out.copy()
    return out


def samples(cube, goal, size, length, count, split, excluded):
    split_seeds = {"pilot": 117317, "test": 883583}
    rng = np.random.default_rng([split_seeds[split], size, length])
    n = 0
    while n < count:
        word = []
        state = cube.solved.copy()
        for _ in range(length):
            a = int(rng.integers(cube.M))
            while word and a == cube.inv[word[-1]]:
                a = int(rng.integers(cube.M))
            word.append(a)
            state = state[cube.gather[a]]
        if state.tobytes() in goal:
            continue
        off = state != cube.solved
        if len(np.unique(state[off] // 2)) != cube.d:
            continue
        k = digest(state)
        if k in excluded:
            continue
        excluded.add(k)
        assert np.array_equal(apply_forward(cube, cube.solved, word), state)
        yield state, word, k
        n += 1


class Beam:
    def __init__(self, cube, goal):
        self.cube = cube
        self.goal = goal
        self.cache = {}

    def search(self, start, weights, cap):
        cube = self.cube
        states = [start]
        paths = [()]
        totals = np.array([0.0])
        seen = {start.tobytes()}
        expansions = 0
        for t in range(cap + 1):
            keys = [s.tobytes() for s in states]
            for key, path in zip(keys, paths):
                suffix = self.goal.get(key)
                if suffix is not None and t + len(suffix) <= cap:
                    return path + suffix, expansions
            if t == cap:
                break
            missing = [i for i, k in enumerate(keys) if k not in self.cache]
            if missing:
                feat = cube.features(np.stack([states[i] for i in missing]))
                for i, f in zip(missing, feat):
                    self.cache[keys[i]] = f
            feats = np.stack([self.cache[k] for k in keys])
            logits = np.asarray(score(feats, weights), dtype=np.float64)
            logits -= logits.max(axis=1, keepdims=True)
            logits -= np.log(np.exp(logits).sum(axis=1, keepdims=True))
            scores = logits + totals[:, None]
            for i, path in enumerate(paths):
                if path:
                    scores[i, cube.inv[path[-1]]] = -np.inf
            expansions += len(states)
            new_states, new_paths, new_totals = [], [], []
            for index in np.argsort(-scores.ravel(), kind="stable"):
                i, a = divmod(int(index), cube.M)
                if not np.isfinite(scores[i, a]):
                    break
                child = states[i][cube.gather[a]]
                k = child.tobytes()
                if k in seen:
                    continue
                seen.add(k)
                new_states.append(child)
                new_paths.append(paths[i] + (a,))
                new_totals.append(scores[i, a])
                if len(new_states) == WIDTH:
                    break
            if not new_states:
                break
            states, paths, totals = new_states, new_paths, np.asarray(new_totals)
        return None, expansions


def rows(path):
    with path.open() as f:
        for line in f:
            yield json.loads(line)


def run(size, split):
    cube = Cube(size, 4)
    goal = build_goal(cube)
    pilot = split == "pilot"
    budgets = BUDGETS[:1] if pilot else BUDGETS
    seeds = SEEDS[:1] if pilot else SEEDS
    settings = [(b, s, arm, load_weights(size, b, s, arm))
                for b in budgets for s in seeds for arm in ("transfer", "scratch")]
    lengths = PILOT_LENGTHS if pilot else json.loads((RESULTS / "selection.json").read_text())["lengths"]
    RESULTS.mkdir(exist_ok=True)
    idsfile = ROOT / "models/results" / f"target_{size}_ids.txt"
    excluded = set(idsfile.read_text().splitlines())
    for path in (ROOT / "models/results").glob(f"*val*_{size}_ids.txt"):
        excluded.update(path.read_text().splitlines())
    if not pilot:
        excluded.update(r["state_sha256"] for r in rows(RESULTS / f"pilot_{size}.jsonl"))
    tokens = list(cube.tokens)
    manifest = {"size": size, "dimension": 4, "actions": tokens, "goal_table": len(goal),
                "stickers": len(cube.solved), "width": WIDTH}
    (RESULTS / f"moves_{size}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    outfile = RESULTS / f"{split}_{size}.jsonl"
    with outfile.with_suffix(".part").open("w") as dest:
        for length in lengths:
            for idx, (state, word, k) in enumerate(samples(cube, goal, size, length,
                                                         12 if pilot else 64, split, excluded)):
                beam = Beam(cube, goal)
                outcomes = []
                for b, seed, arm, weights in settings:
                    solution, expanded = beam.search(state, weights, length + 2)
                    if solution is not None:
                        assert len(solution) <= length + 2
                        assert np.array_equal(apply_forward(cube, state, solution), cube.solved)
                    outcomes.append({"budget": b, "seed": seed, "arm": arm, "expanded": expanded,
                                     "solution": None if solution is None else [tokens[a] for a in solution]})
                print(json.dumps({"size": size, "case": idx + 1, "walk": length, "state_sha256": k,
                                  "scramble": [tokens[a] for a in word], "outcomes": outcomes},
                                 separators=(",", ":")), file=dest)
            dest.flush()
            print(split, size, "completed length", length, flush=True)
    outfile.with_suffix(".part").replace(outfile)


def select():
    pooled = {}
    for length in PILOT_LENGTHS:
        outcomes = [x["solution"] is not None for size in (2, 3, 4, 5)
                    for row in rows(RESULTS / f"pilot_{size}.jsonl") if row["walk"] == length
                    for x in row["outcomes"]]
        assert len(outcomes) == 4 * 12 * 2
        pooled[length] = float(np.mean(outcomes))
    targets = [0.80, 0.55, 0.30]
    best = min(combinations(PILOT_LENGTHS, 3),
               key=lambda depths: sum((pooled[d] - t)**2 for d, t in zip(depths, targets)))
    result = {"lengths": best, "pooled_pilot_rates": pooled, "targets": targets}
    (RESULTS / "selection.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


def verify():
    evidence = {}
    for size in (2, 3, 4, 5):
        cube = Cube(size, 4)
        decode = {tok: a for a, tok in enumerate(cube.tokens)}
        assert len(decode) == cube.M
        actual = json.loads((RESULTS / f"moves_{size}.json").read_text())
        assert actual["actions"] == list(cube.tokens)
        seen = set((ROOT / "models/results" / f"target_{size}_ids.txt").read_text().splitlines())
        counts = {}
        for split in ("pilot", "test"):
            successes = 0
            with_inner_turn = 0
            cases = list(rows(RESULTS / f"{split}_{size}.jsonl"))
            assert len(cases) == (72 if split == "pilot" else 192)
            for r in cases:
                state = apply_forward(cube, cube.solved, [decode[tok] for tok in r["scramble"]])
                assert len(np.unique(state[state != cube.solved] // 2)) == 4
                with_inner_turn += int(any(abs(cube.moves[decode[tok]]["layer"]) < size-1 for tok in r["scramble"]))
                h = digest(state)
                assert h == r["state_sha256"] and h not in seen
                seen.add(h)
                assert len(r["scramble"]) == r["walk"]
                for m in r["outcomes"]:
                    if m["solution"] is not None:
                        word = [decode[tok] for tok in m["solution"]]
                        assert np.array_equal(apply_forward(cube, state, word), cube.solved)
                        assert len(word) <= r["walk"] + 2
                        successes += 1
            counts[split] = {"cases": len(cases), "verified_solutions": successes,
                             "cases_using_inner_turn": with_inner_turn, "all_four_axes_displaced": len(cases)}
        evidence[size] = counts
        print(size, counts)
    (RESULTS / "verification.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["pilot", "test", "select", "verify"])
    parser.add_argument("--size", type=int, choices=[2, 3, 4, 5])
    args = parser.parse_args()
    if args.stage == "select":
        select()
    elif args.stage == "verify":
        verify()
    elif args.size is None:
        parser.error("--size is required for a search")
    else:
        run(args.size, args.stage)
