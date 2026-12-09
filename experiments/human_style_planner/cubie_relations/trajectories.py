"""Greedy, loop-free extended-cross trajectories with a fixed 16-turn cap."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
import joblib
from threadpoolctl import threadpool_limits
from observations import HERE, ROOT, TRANS, GOAL_S, load, observe
from value_observations import tables, state_observations
from values import ValueNet
from classical import rule
from memory_classic import SECOND

sys.path.insert(0, str(ROOT / "pattern_witness"))
from score import cluster
from terminal import visible_finish, near_goal

DIGIT = 24 ** np.arange(6)


def encode(st):
    return st @ DIGIT


def rollout(starts, cost, cap=16, batch=96, horizon=1):
    n = len(starts)
    s = starts.copy()
    finished = np.full(n, -1, np.int16)
    path = np.full((n, cap), -1, np.int8)
    hist = np.full((n, cap + 1), -1, np.int64)
    hist[:, 0] = encode(s)
    for step in range(cap):
        active = np.where((finished < 0) & (hist[:, step] >= 0))[0]
        if not len(active):
            break
        for ids in np.array_split(active, max(1, (len(active) + batch - 1) // batch)):
            st = s[ids]
            ch = TRANS[np.arange(6), np.arange(18)[:, None], st[:, None, :]]
            scores = cost(st, ch)
            visited = np.any(
                encode(ch)[:, :, None] == hist[ids, None, : step + 1], axis=-1
            )
            if step:
                visited |= (
                    np.arange(18)[None, :] // 3 == (path[ids, step - 1] // 3)[:, None]
                )
            # Choose any shortest legal terminal sequence visible to this policy.
            # Commit its remaining legal sequence before requesting another score.
            nearby = near_goal(horizon)
            for index, row in enumerate(ids):
                if hist[row, step] not in nearby:
                    continue
                prev = int(path[row, step - 1]) // 3 if step else -1
                seq = visible_finish(
                    s[row], prev, set(hist[row, : step + 1]), min(horizon, cap - step)
                )
                if seq:
                    destination = s[row].copy()
                    for j, turn in enumerate(seq):
                        path[row, step + j] = turn
                        destination = TRANS[np.arange(6), turn, destination]
                        hist[row, step + j + 1] = encode(destination)
                    assert np.array_equal(destination, GOAL_S)
                    s[row] = destination
                    finished[row] = step + len(seq)
                    visited[index, :] = True
            scores = np.where(visited, np.inf, scores)
            move = scores.argmin(1)
            live = scores[np.arange(len(ids)), move] != np.inf
            dest = ids[live]
            turn = move[live]
            s[dest] = ch[np.where(live)[0], turn]
            hist[dest, step + 1] = encode(s[dest])
            path[dest, step] = turn
            solved = (s[dest] == GOAL_S).all(1)
            finished[dest[solved]] = step + 1
    # Replay each predicted trajectory independently.
    for i, source in enumerate(starts):
        after = source.copy()
        prev = -1
        seen = {int(encode(after))}
        done = False
        for m in path[i]:
            if m < 0:
                break
            assert m // 3 != prev
            after = TRANS[np.arange(6), m, after]
            key = int(encode(after))
            assert key not in seen
            seen.add(key)
            prev = m // 3
            done = np.array_equal(after, GOAL_S)
        assert done == (finished[i] >= 0)
    return finished, path


def main(a):
    torch.set_num_threads(2)
    lib = load()
    tabs = tables()
    results = {}
    rules = json.loads((a.out / "classic.json").read_text())
    vres = json.loads((a.out / "values.json").read_text())
    coef = vres["rule_weight"]
    tree = joblib.load(a.out / "value_tree.joblib")
    selection = {}
    for m in ["v_graph", "v_mlp"]:
        ck = torch.load(a.out / f"{m}-24-116.pt", map_location="cpu", weights_only=True)
        model = ValueNet(m, 24)
        model.load_state_dict(ck["state"])
        selection[m] = model.to(a.device).eval()

    def net_score(nn, x):
        with torch.inference_mode():
            q = torch.as_tensor(x, device=a.device)
            vals = []
            for c in q.split(2048):
                vals.append(
                    c[:, 27:].amax(1)
                    + nn(c).softmax(-1)
                    @ torch.arange(7, device=a.device, dtype=torch.float32)
                )
            return torch.cat(vals).cpu().numpy()

    weights = {"v_graph": 0.05, "v_mlp": 0.05}
    if a.backup:
        with (a.out / "backup_value.json").open() as f:
            weights = json.load(f)["weights"]

    def cost(k, st, ch):
        if k.startswith("back_"):
            grand = TRANS[np.arange(6), SECOND[:, :, None], ch[:, :, None, :]]
            merged = np.concatenate([ch[:, :, None, :], grand], 2)
            x = state_observations(merged.reshape(-1, 6), tabs)
            name = k[5:]
            if name == "trees":
                vals = x[:, 27:].max(1) + tree.predict(x)
            else:
                vals = net_score(selection[name], x)
            vals = vals.reshape(len(st), 18, 16)
            return vals[:, :, 1:].min(-1) + weights.get(name, 0) * vals[:, :, 0]
        if k == "two_ply_rule":
            return -rule(observe(lib, st), rules["w"], rules["beta"])
        x = state_observations(ch.reshape(-1, 6), tabs)
        if k in ["v_graph", "v_mlp"]:
            v = net_score(selection[k], x)
        elif k == "trees":
            v = x[:, 27:].max(1) + tree.predict(x)
        elif k == "small_rule":
            v = x[:, 27:].max(1) + coef * x[:, 27:].mean(1)
        else:
            raise ValueError(k)
        return v.reshape(len(st), 18)

    rng = np.random.default_rng(928145)
    for sp in a.parts:
        ar = np.load(a.labels / f"{sp}-labels.npz")
        if sp == "official":
            ind = np.arange(len(ar["s"]))
        else:
            ind = np.sort(
                rng.choice(len(ar["s"]), min(a.n, len(ar["s"])), replace=False)
            )
        data = ar["s"][ind]
        d = ar["d"][ind]
        groups = (
            np.load(a.labels / "meta.npz")["competitions"][ind]
            if sp == "extra"
            else np.arange(len(d))
        )
        _, inv = np.unique(groups, return_inverse=True)
        counts = {}
        paths = {}
        hits = {}
        completed = {}
        for k in (
            ["back_v_graph", "back_v_mlp", "back_trees", "two_ply_rule"]
            if a.backup
            else ["v_graph", "v_mlp", "trees", "small_rule", "two_ply_rule"]
        ):
            fin, path = rollout(
                data,
                lambda s, c: cost(k, s, c),
                batch=24 if a.backup else 96,
                horizon=2 if k.startswith("back_") or k == "two_ply_rule" else 1,
            )
            assert (fin[(fin >= 0)] >= d[fin >= 0]).all()
            paths[k] = path
            paths[k + "_length"] = fin
            hits[k] = (fin == d).astype(int)
            completed[k] = (fin >= 0).astype(int)
            counts[k] = dict(
                shortest=int(hits[k].sum()),
                solved16=int(completed[k].sum()),
                shortest_rate=float(hits[k].mean()),
                solved16_rate=float(completed[k].mean()),
                mean_completed_turns=float(fin[fin >= 0].mean()),
            )
            print(sp, k, counts[k], flush=True)
        main_graph = "back_v_graph" if a.backup else "v_graph"
        prefix = "backup_" if a.backup else ""
        results[sp] = dict(
            n=len(ind),
            metrics=counts,
            paired_shortest={
                k: cluster(hits[main_graph] - v, inv)
                for k, v in hits.items()
                if k != main_graph
            },
            paired_solved16={
                k: cluster(completed[main_graph] - v, inv)
                for k, v in completed.items()
                if k != main_graph
            },
        )
        np.savez_compressed(
            a.out / f"{prefix}trajectory_{sp}.npz",
            index=ind,
            start=data,
            exact_depth=d,
            **paths,
        )
    (a.out / (prefix + "trajectories.json")).write_text(
        json.dumps(
            dict(seed=928145, max_turns=16, terminal_aware=True, panels=results),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--n", type=int, default=1600)
    p.add_argument("--device", default="cpu")
    p.add_argument("--backup", action="store_true")
    p.add_argument("--parts", nargs="+", default=["validation", "extra", "official"])
    with threadpool_limits(limits=2):
        main(p.parse_args())
