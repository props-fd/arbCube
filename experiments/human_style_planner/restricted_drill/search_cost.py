"""Optimal full-cube A* search using identical admissible heuristics, with learned tie ordering."""

import argparse
import heapq
import json
from pathlib import Path
import ctypes as C
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from prepare import HERE, KEY, UINT, lib, transitions
from evaluate import freeze, load_models, interval


def plan(bank, scorer, starts, grammar, goal, cap):
    # All scored states have the same d+h priority policy. The network is used only
    # to break equal lower bounds, so the first goal popped is optimal.
    counter = [0 for _ in starts]
    opened = [[(0, 0.0, 0, int(s), ())] for s in starts]
    best = [{int(s): 0} for s in starts]
    expanded = np.zeros(len(starts), int)
    sol = [None for _ in starts]
    scored = 0
    for _ in range(cap + 1):
        active = []
        current = []
        for i, queue in enumerate(opened):
            if sol[i] is not None or expanded[i] >= cap:
                continue
            while queue:
                f, nll, _, st, path = heapq.heappop(queue)
                if best[i].get(st) != len(path):
                    continue
                if st == goal:
                    sol[i] = path
                else:
                    active.append(i)
                    current.append((st, path, nll))
                    expanded[i] += 1
                break
        if not active:
            break
        b = np.array([s for s, p, k in current], np.uint64)
        g = grammar[active].astype(np.uint8)
        x = np.empty((len(b), 6, 7, 2), np.uint8)
        children = np.empty((len(b), 6), np.uint64)
        bank.visited_observations(b, g, len(b), x)
        bank.successors(b, len(b), children)
        raw = scorer(x)
        raw -= raw.max(1, keepdims=True)
        neglog = np.log(np.exp(raw).sum(1, keepdims=True)) - raw
        scored += len(b)
        for j, i in enumerate(active):
            _, path, previous = current[j]
            candidate_g = len(path) + 1
            for m in np.flatnonzero(x[j, :, 0, 0] < 255):
                state = int(children[j, m])
                if best[i].get(state, 100000) <= candidate_g:
                    continue
                best[i][state] = candidate_g
                # Maximum of two exact component distances is an admissible heuristic.
                h = int(x[j, m, 0].max())
                counter[i] += 1
                heapq.heappush(
                    opened[i],
                    (
                        candidate_g + h,
                        previous + float(neglog[j, m]),
                        counter[i],
                        state,
                        (*path, int(m)),
                    ),
                )
    return sol, expanded


def main(a):
    torch.set_num_threads(2)
    methods = load_models(a.out, freeze(a.out))
    bank = lib(a.root)
    bank.visited_observations.argtypes = [KEY, UINT, C.c_int, UINT]
    bank.successors.argtypes = [KEY, C.c_int, KEY]
    _, p = transitions(a.root)
    goal = sum(int(q) << (5 * i) for i, q in enumerate(p))
    rows = dict(np.load(a.cache / "test.npz"))
    take = 32
    b = np.repeat(rows["board"][:take], 4)
    g = np.tile(np.arange(4), take)
    d = rows["d"][:take].ravel()
    from cube import GOAL, apply

    inverse = np.array([2, 1, 0, 5, 4, 3])
    stats = {}
    counts = {}
    for k in ["classical", "linear", "shared", "graph"]:
        result, expanded = plan(bank, methods[k], b, g, goal, 1600)
        solved = 0
        for i, path in enumerate(result):
            if path is not None:
                assert len(path) == d[i]
                j = i // 4
                scr = inverse[rows["routes"][j, 3, : rows["d"][j, 3]][::-1]].tolist()
                assert np.array_equal(apply(GOAL, scr + list(path)), GOAL)
                solved += 1
        counts[k] = expanded
        stats[k] = dict(
            n=len(d),
            solved_and_shortest=solved,
            mean_expanded=float(expanded.mean()),
            median_expanded=float(np.median(expanded)),
            max_expanded=int(expanded.max()),
        )
    stats["graph_minus_expansions"] = {
        k: interval((counts["graph"] - v).reshape(-1, 4))
        for k, v in counts.items()
        if k != "graph"
    }
    (a.out / "astar.json").write_text(json.dumps(stats, indent=2) + "\n")
    np.savez_compressed(a.out / "astar_rows.npz", board=b, grammar=g, depth=d, **counts)
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE.parent)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    with threadpool_limits(limits=2):
        main(p.parse_args())
