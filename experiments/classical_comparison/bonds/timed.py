"""Matched per-instance CPU deadlines with a stronger three-turn perimeter for everyone."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from train import engine, key, HERE, ROOT
from pose import FrameGraph
from evaluate import Scorer
from fast import FastFrame

sys.path.insert(0, str(HERE.parent / "optimal"))
from solver import OrientedPieces, backward_table
from pairs import JointPatterns

DEADLINE = 0.015
WIDTHS = (2, 4, 8, 16, 32)


def logp(x):
    z = x - x.max(-1, keepdims=True)
    return z - np.log(np.exp(z).sum(-1, keepdims=True))


class Search:
    def __init__(self, cube):
        self.c = cube
        t = time.perf_counter()
        self.p = OrientedPieces(cube)
        self.pair = JointPatterns(self.p)
        self.goal = backward_table(cube, 3)
        self.table_time = time.perf_counter() - t
        t = time.perf_counter()
        graph = FrameGraph(cube)
        self.fast = FastFrame(graph)
        self.models = {m: Scorer(graph, m).model for m in ("3d_graph", "4d_graph", "4d_node")}
        self.graph_time = time.perf_counter() - t
        self.cost = {
            "hand": [1, 1, 1, 1, 1, 1],
            "local": [1, 1, 1, 0, 0, 0],
            "edge": [0.25, 2, 1, 0.25, 2, 1],
            "rigid": [0, 0, 0, 1, 1, 1],
        }
        self.cost = {k: np.array(v, dtype="float32") for k, v in self.cost.items()}

    @torch.inference_mode()
    def score(self, states, previous, cfg, method, temp):
        if method in ("pdb", "pdb2", "pair"):
            next_cfg = self.p.move[:, cfg].transpose(1, 0, 2)
            if method == "pair":
                d = self.pair.distances(next_cfg)
            else:
                d = self.p.dist[self.p.piece_ids, next_cfg]
            return (
                (-(d * d).sum(-1) if method in ("pdb2", "pair") else -d.sum(-1)).astype("float64"),
                next_cfg,
                None,
            )
        if method in self.cost:
            h = self.fast.describe(states, False) @ self.cost[method]
        else:
            h = self.models[method](torch.from_numpy(self.fast.describe(states))).numpy()
        ranked = previous[:, None] + logp(h * temp)
        return ranked, None, ranked

    def solve(self, state, spec, limit, deadline=DEADLINE):
        begin = time.process_time()
        method, width, temp = spec
        c = self.c
        paths = [()]
        states = state[None]
        seen = {state.tobytes()}
        expanded = 0
        cfg = self.p.encode(state)[None] if method in ("pdb", "pdb2", "pair") else None
        prior = np.zeros(1)

        def finish(path):
            elapsed = time.process_time() - begin
            return (path if elapsed <= deadline else None), expanded, elapsed

        for depth in range(limit + 1):
            for i, st in enumerate(states):
                suffix = self.goal.get(st.tobytes())
                if suffix is not None and len(suffix) + depth <= limit:
                    return finish(paths[i] + suffix)
            if depth == limit or time.process_time() - begin >= deadline:
                break
            states_child = states[:, c.gather]
            # Two independent solvers get the same chance to finish before consuming inference time.
            for i, block in enumerate(states_child):
                for act, child in enumerate(block):
                    suffix = self.goal.get(child.tobytes())
                    if suffix is not None and len(suffix) + depth + 1 <= limit:
                        expanded += i + 1
                        return finish(paths[i] + (act,) + suffix)
            expanded += len(states)
            if time.process_time() - begin >= deadline:
                break
            scores, all_cfg, policy = self.score(states, prior, cfg, method, temp)
            if depth:
                scores[np.arange(len(paths)), [c.inv[p[-1]] for p in paths]] = -np.inf
            order = np.argsort(-scores.ravel(), kind="stable")
            parents = []
            acts = []
            for idx in order:
                i, a = divmod(int(idx), c.M)
                if not np.isfinite(scores[i, a]):
                    break
                k = states_child[i, a].tobytes()
                if k in seen:
                    continue
                seen.add(k)
                parents.append(i)
                acts.append(a)
                if len(acts) == width:
                    break
            if not acts:
                break
            states = states_child[parents, acts]
            paths = [paths[i] + (a,) for i, a in zip(parents, acts)]
            if all_cfg is not None:
                cfg = all_cfg[parents, acts]
            if policy is not None:
                prior = policy[parents, acts]
        return finish(None)


def run(root, compact=False):
    Cube = engine(root)
    from puzzle import color_string, encode_move, sample, replay

    torch.set_num_threads(1)
    c = Cube("3333")
    if compact:
        from compact import CompactSearch

        planner = CompactSearch(c)
    else:
        planner = Search(c)
    prefix = "compact_budget" if compact else "timed"
    excluded = set((HERE / "results/fitting_ids_4d.txt").read_text().split())
    prior_suites = ["val", "test", "confirmation"] + (["timed"] if compact else [])
    for suite in prior_suites:
        path = HERE / "results" / f"{suite}_paths.jsonl"
        for line in path.read_text().splitlines():
            r = json.loads(line)
            s = np.array(["aAbBcCdD".index(ch) for ch in r["start"]], dtype="uint8")
            excluded.add(key(s))

    def cases(seed, n):
        rows = []
        for depth in (8, 10, 12):
            ct = 0
            for state, word in sample(c, depth, n + 32, seed):
                state = state.astype("uint8")
                k = key(state)
                if k in excluded:
                    continue
                excluded.add(k)
                rows.append((state, word, depth))
                ct += 1
                if ct == n:
                    break
            assert ct == n
        return rows

    valid = cases(593147, 16) if compact else cases(2487228, 12)
    test = cases(180413, 128) if compact else cases(14579903, 64)
    option = {}
    for cat, methods in [
        ("classic", ["pdb", "pdb2", "pair", "hand", "local", "rigid", "edge"]),
        ("learned", ["4d_graph"]),
        ("source3", ["3d_graph"]),
        ("node", ["4d_node"]),
    ]:
        option[cat] = [
            (m, w, t)
            for w in WIDTHS
            for m in methods
            for t in ((2.0, 6.0) if m in planner.cost else (1.0,))
        ]
    if compact:
        for cat, d in (("learned", 4), ("source3", 3)):
            option[cat] += [
                (f"{d}d_compact{size}", w, t) for w in WIDTHS for size in (1, 8) for t in (0.7, 1.4)
            ]
        option["context_free"] = [("4d_nocontext", w, t) for w in WIDTHS for t in (0.7, 1.4)]
    # Warm every code path before timing.
    for cat in option:
        for m in dict.fromkeys(v[0] for v in option[cat]):
            planner.solve(valid[0][0], (m, 4, 1.0), 10, 0.10)
    selected = {}
    scores = {}
    allopts = [v for candidates in option.values() for v in candidates]
    rng = np.random.default_rng(89771)
    for s in allopts:
        scores[s] = [0, 0.0]
    for idx, (state, _, depth) in enumerate(valid):
        for i in rng.permutation(len(allopts)):
            s = allopts[i]
            path, _, elapsed = planner.solve(state, s, depth + 2)
            if path is not None:
                assert np.array_equal(replay(c, state, path), c.solved)
            scores[s][0] += path is not None
            scores[s][1] += elapsed
    winner = lambda options: min(options, key=lambda s: (-scores[s][0], scores[s][1]))
    for cat, options in option.items():
        selected[cat] = winner(options)
    selected["best_pdb"] = winner([v for v in option["classic"] if v[0] in ("pdb", "pdb2", "pair")])
    selected["best_hand"] = winner([v for v in option["classic"] if v[0] in planner.cost])
    selected["best_pair"] = winner([v for v in option["classic"] if v[0] == "pair"])
    file = HERE / "results" / f"{prefix}_selection.json"
    file.write_text(
        json.dumps(
            dict(
                chosen=selected,
                validation=[dict(spec=k, solved=v[0], cpu=v[1]) for k, v in scores.items()],
                pdb_and_perimeter_setup=planner.table_time,
                frame_and_compile_setup=planner.graph_time,
            ),
            indent=2,
        )
        + "\n"
    )
    print(selected, flush=True)
    unique = list(dict.fromkeys(selected.values()))
    read = lambda word: " ".join(encode_move(c.moves[a]) for a in word)
    groups = defaultdict(list)
    with (HERE / "results" / f"{prefix}_paths.jsonl").open("w") as out:
        for idx, (state, word, depth) in enumerate(test):
            assert np.array_equal(replay(c, c.solved, word), state)
            results = {}
            for j in rng.permutation(len(unique)):
                spec = unique[j]
                path, expanded, elapsed = planner.solve(state, spec, depth + 2)
                if path is not None:
                    assert len(path) <= depth + 2 and np.array_equal(
                        replay(c, state, path), c.solved
                    )
                results[spec] = dict(
                    solution=read(path) if path is not None else None,
                    cpu=elapsed,
                    expanded=expanded,
                )
            methods = {k: results[v] for k, v in selected.items()}
            for k, m in methods.items():
                groups[k].append(m["solution"] is not None)
            print(
                json.dumps(
                    dict(
                        case=idx,
                        walk=depth,
                        scramble=read(word),
                        start=color_string(state),
                        methods=methods,
                    )
                ),
                file=out,
                flush=True,
            )
    contrasts = {}
    ix = rng.integers(0, len(test), size=(20000, len(test)))
    for m in ("learned", "source3"):
        delta = np.array(groups[m], dtype=float) - np.array(groups["classic"], dtype=float)
        contrasts[m] = [delta.mean(), *np.quantile(delta[ix].mean(1), [0.0125, 0.9875])]
    summary = dict(
        selected=selected,
        by_depth={k: np.array(v).reshape(3, -1).sum(1).tolist() for k, v in groups.items()},
        contrasts=contrasts,
    )
    print(summary, flush=True)
    (HERE / "results" / f"{prefix}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=ROOT)
    p.add_argument("--compact", action="store_true")
    a = p.parse_args()
    run(a.repo.resolve(), a.compact)
