"""Calibrate an equal-resource whole-board beam with a deterministic shallow endgame."""

import argparse
import ctypes as C
import json
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from prepare import HERE, KEY, UINT, lib, transitions
from evaluate import freeze, load_models, interval

GATES = ("none", "heuristic6", "heuristic8", "first_only")
WEIGHTS = (0.0, 0.25, 0.75)
INVERSE = (2, 1, 0, 5, 4, 3)


def bridge(bank, goal, limit):
    tables = []
    for g in range(4):
        allowed = tuple(a for a in range(6) if a % 3 != 1 or (g & (1 << (a // 3))))
        table = {goal: ()}
        layer = [goal]
        for depth in range(limit):
            next_layer = []
            for st in layer:
                for a in allowed:
                    child = bank.next_board(st, a)
                    if child not in table:
                        table[child] = (INVERSE[a], *table[st])
                        next_layer.append(child)
            layer = next_layer
        tables.append(table)
    return tables


class Observations:
    def __init__(self, bank, methods):
        self.bank = bank
        self.methods = methods
        self.cache = {}

    def query(self, states, grammars):
        keys = list(zip(states, grammars))
        missing = list(dict.fromkeys(k for k in keys if k not in self.cache))
        if missing:
            b = np.array([k[0] for k in missing], np.uint64)
            g = np.array([k[1] for k in missing], np.uint8)
            x = np.empty((len(b), 6, 7, 2), np.uint8)
            self.bank.visited_observations(b, g, len(b), x)
            nxt = np.empty((len(b), 6), np.uint64)
            self.bank.successors(b, len(b), nxt)
            nll = {}
            for k, fun in self.methods.items():
                scores = fun(x)
                scores = scores - scores.max(1, keepdims=True)
                nll[k] = np.log(np.exp(scores).sum(1, keepdims=True)) - scores
            # The maximum of two independent exact relaxations is an admissible child bound.
            h = x[:, :, 0, :].max(-1)
            for i, key in enumerate(missing):
                self.cache[key] = (nxt[i], h[i], {k: v[i] for k, v in nll.items()})
        return [self.cache[k] for k in keys]


def plan(data, tables, model, starts, grammar, gate, weight, width=8, cap=24):
    n = len(starts)
    out = [None] * n
    expanded = np.zeros(n, int)
    frontier = [[(int(s), (), 0.0)] for s in starts]
    visited = [{int(s)} for s in starts]
    for depth in range(cap):
        entries = [(i, *v) for i, ff in enumerate(frontier) for v in ff]
        if not entries:
            break
        obs = data.query([a[1] for a in entries], [int(grammar[a[0]]) for a in entries])
        candidates = [{} for _ in starts]
        terminals = [[] for _ in starts]
        for (i, st, path, previous), (nxt, h, nll) in zip(entries, obs):
            expanded[i] += 1
            use_classic = (
                (gate == "first_only" and depth > 0)
                or (gate == "heuristic6" and 1 + h.min() <= 6)
                or (gate == "heuristic8" and 1 + h.min() <= 8)
            )
            part = nll["classical" if use_classic else model]
            g = int(grammar[i])
            for m in np.flatnonzero(h < 255):
                state = int(nxt[m])
                cost = previous + float(part[m])
                seq = (*path, int(m))
                suffix = tables[g].get(state)
                if suffix is not None and len(seq) + len(suffix) <= cap:
                    terminals[i].append((len(seq) + len(suffix), cost, seq + suffix))
                    continue
                if state in visited[i]:
                    continue
                # Deterministic action/board ordering is shared across methods.
                priority = float(h[m]) + weight * cost
                rec = (priority, cost, seq)
                if state not in candidates[i] or rec < candidates[i][state]:
                    candidates[i][state] = rec
        frontier = []
        for i, cc in enumerate(candidates):
            if out[i] is not None:
                frontier.append([])
                continue
            if terminals[i]:
                out[i] = min(terminals[i])[2]
                frontier.append([])
                continue
            accept = sorted(cc.items(), key=lambda v: (v[1][0], v[1][1], v[0]))[:width]
            frontier.append([(s, vals[2], vals[1]) for s, vals in accept])
            visited[i].update(s for s, _ in accept)
    return out, expanded


def stats(paths, exp, dist):
    v = np.array([-1 if p is None else len(p) for p in paths])
    return {
        "n": len(v),
        "solved": int((v >= 0).sum()),
        "shortest": int((v == dist).sum()),
        "mean_expanded": float(exp.mean()),
        "mean_length_among_solved": float(v[v >= 0].mean()) if (v >= 0).any() else None,
    }


def main(a):
    torch.set_num_threads(2)
    opts = json.loads((HERE / "beam_protocol.json").read_text())
    bank = lib(a.root)
    bank.next_board.argtypes = [C.c_uint64, C.c_int]
    bank.next_board.restype = C.c_uint64
    bank.visited_observations.argtypes = [KEY, UINT, C.c_int, UINT]
    bank.successors.argtypes = [KEY, C.c_int, KEY]
    _, pieces = transitions(a.root)
    goal = sum(int(p) << (5 * i) for i, p in enumerate(pieces))
    tables = bridge(bank, goal, 4)
    all_methods = load_models(a.out, freeze(a.out))
    keys = ("classical", "linear", "shared", "graph")
    methods = {k: all_methods[k] for k in keys}
    modes = (*keys, "graph_first")
    z = dict(np.load(a.cache / "validation.npz"))
    n = 64
    st = np.repeat(z["board"][:n], 4)
    g = np.tile(np.arange(4), n)
    d = z["d"][:n].ravel()
    observations = Observations(bank, methods)
    validation = {}
    picked = {}
    for k in modes:
        trials = []
        fn = "graph" if k == "graph_first" else k
        gates = (
            ("first_only",)
            if k == "graph_first"
            else (("none",) if k == "classical" else GATES)
        )
        for gate in gates:
            for w in WEIGHTS:
                paths, expanded = plan(observations, tables, fn, st, g, gate, w)
                trials.append(dict(gate=gate, weight=w, **stats(paths, expanded, d)))
        sel = max(
            trials,
            key=lambda row: (row["shortest"], row["solved"], -row["mean_expanded"]),
        )
        picked[k] = {"gate": sel["gate"], "weight": sel["weight"]}
        validation[k] = trials
        print("validation", k, sel, flush=True)
    (a.out / "beam_selection.json").write_text(
        json.dumps(
            {
                "selection": picked,
                "grammar_suffix_table_sizes": [len(t) for t in tables],
                "validation": validation,
            },
            indent=2,
        )
        + "\n"
    )
    del observations
    from cube import GOAL, apply

    z = dict(np.load(a.cache / "test.npz"))
    names = ["U", "U2", "U'", "R", "R2", "R'"]
    report = {}
    for label, sl in [("original_64", slice(0, 64)), ("new_128", slice(64, 192))]:
        obs = Observations(bank, methods)
        b = z["board"][sl]
        N = len(b)
        st = np.repeat(b, 4)
        g = np.tile(np.arange(4), N)
        d = z["d"][sl].ravel()
        model_reports = {}
        solns = {}
        hit = {}
        done = {}
        ex = {}
        # A uniform tie break at zero weight is a separate pure h-first baseline.
        for k in modes:
            sel = picked[k]
            paths, expanded = plan(
                obs,
                tables,
                "graph" if k == "graph_first" else k,
                st,
                g,
                sel["gate"],
                sel["weight"],
            )
            model_reports[k] = stats(paths, expanded, d)
            solns[k] = paths
            ex[k] = expanded.reshape(N, 4)
            lengths = np.array([-1 if p is None else len(p) for p in paths])
            hit[k] = (lengths == d).astype(int).reshape(N, 4)
            done[k] = (lengths >= 0).astype(int).reshape(N, 4)
        for comp, values in [("shortest", hit), ("solved", done), ("expanded", ex)]:
            model_reports["graph_minus_" + comp] = {
                k: interval(values["graph"] - v)
                for k, v in values.items()
                if k != "graph"
            }
        with (a.out / f"hybrid_paths_{label}.jsonl").open("w") as f:
            for i in range(len(st)):
                j = i // 4
                zj = j + (sl.start or 0)
                gr = i % 4
                scr = np.array(INVERSE)[
                    z["routes"][zj, 3, : z["d"][zj, 3]][::-1]
                ].tolist()
                display = lambda seq: " ".join(names[m] for m in seq)
                sols = {}
                for k, paths in solns.items():
                    seq = paths[i]
                    if seq is not None:
                        assert all(m % 3 != 1 or (gr & (1 << (m // 3))) for m in seq)
                        assert np.array_equal(apply(GOAL, scr + list(seq)), GOAL)
                    sols[k] = None if seq is None else display(seq)
                ref = z["routes"][zj, gr, : d[i]]
                f.write(
                    json.dumps(
                        dict(
                            board=str(st[i]),
                            grammar=gr,
                            scramble=display(scr),
                            optimal=display(ref),
                            solutions=sols,
                        )
                    )
                    + "\n"
                )
        report[label] = model_reports
        print(
            "test",
            label,
            {
                k: (model_reports[k]["solved"], model_reports[k]["shortest"])
                for k in modes
            },
            flush=True,
        )
    (a.out / "hybrid.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE.parent)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    with threadpool_limits(limits=2):
        main(p.parse_args())
