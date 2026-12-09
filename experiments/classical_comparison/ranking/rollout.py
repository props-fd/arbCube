"""Blindly return full paths with a fixed search graph and shared exact finishing table."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from features import Featurizer
from scores import SearchGNN
from transfer import LinearLookahead, descriptor

HERE = Path(__file__).resolve().parent


def table(cube, radius):
    start = cube.solved.astype("uint8").tobytes()
    suffix = {start: ()}
    layer = [start]
    for _ in range(radius):
        following = []
        for key in layer:
            for action, state in enumerate(np.frombuffer(key, np.uint8)[cube.gather]):
                t = state.tobytes()
                if t not in suffix:
                    suffix[t] = (int(cube.inv[action]),) + suffix[key]
                    following.append(t)
        layer = following
    return suffix


def classical_square(engine, states):
    t = engine.tables
    start = t.encode(states)
    children, scores = t.successors(start)
    m = engine.cube.M
    first = scores["square"]
    flat = [q.transpose(0, 2, 1).reshape(-1, q.shape[1]) for q in children]
    second = np.zeros((len(states) * m, m), np.int32)
    for piece, config in zip(t.types, flat):
        nxt = piece.transition[config]
        dist = piece.dist[piece.rows[None, :, None], nxt].astype(np.int16)
        second += (dist**2).sum(1)
    second = second.reshape(len(states), m, m)
    second[:, np.arange(m), engine.cube.inv] = 2**26
    return -second.min(-1).astype(np.int64) * 10000 - first


def scores(engine, states, name, nn_model, mean, scale):
    if name == "classical_2ply":
        return classical_square(engine, states)
    raw = engine(states)
    cube = engine.cube
    if name == "linear_lookahead":
        raw = tuple(descriptor(z, cube) for z in raw)
    mask = torch.from_numpy(np.arange(cube.M)[None, :] != cube.inv[:, None])
    with torch.no_grad():
        return nn_model(
            *(torch.from_numpy((v.astype("float32") - mean) / scale) for v in raw), mask
        ).numpy()


class FrontierFinish:
    """Probe the shared three-turn goal table on every successor and grandchild."""

    def __init__(self, cube, finishes):
        self.finishes = finishes
        self.words = [(m,) for m in range(cube.M)]
        self.words.extend((m, n) for m in range(cube.M) for n in range(cube.M) if n != cube.inv[m])
        self.perms = np.array(
            [
                cube.gather[w[0]] if len(w) == 1 else cube.gather[w[0]][cube.gather[w[1]]]
                for w in self.words
            ],
            dtype=np.int32,
        )

    def __call__(self, state, remaining):
        direct = self.finishes.get(state.tobytes())
        if direct is not None:
            return direct if len(direct) <= remaining else None
        best = None
        for word, new in zip(self.words, state[self.perms]):
            hit = self.finishes.get(new.tobytes())
            if (
                hit is not None
                and len(word) + len(hit) <= remaining
                and (best is None or len(word) + len(hit) < len(best))
            ):
                best = word + hit
                if len(best) == 4:
                    break
        return best


def evaluate(repo, probe):
    sys.path.insert(0, str(repo / "experiments/dimension_transfer/solutions"))
    from puzzle import load_engine, color_string, decode_move, encode_move, replay, witnesses

    torch.set_num_threads(1)
    cube = load_engine(repo / "cubetransfer.zip")("3333")
    engine = Featurizer(cube)
    goal_table = table(cube, 3)
    finish_probe = FrontierFinish(cube, goal_table) if probe else None
    rows = [json.loads(l) for l in (HERE / "results/cases.jsonl").read_text().splitlines()]
    seen = {r["start"] for r in rows}
    rows = [dict(r, cohort="certified") for r in rows if r["split"] == "test"]
    for depth in (7, 9, 11):
        rng = np.random.default_rng([830249, depth])
        n = 0
        while n < 96:
            ss, ww = cube.walks(32, depth, rng)
            for s, w in zip(ss[:, -1], ww):
                key = color_string(s)
                if key in seen or not all(witnesses(cube, s)):
                    continue
                seen.add(key)
                n += 1
                rows.append(
                    dict(
                        cohort="fresh",
                        depth=depth,
                        case=n,
                        start=key,
                        scramble=" ".join(encode_move(cube.moves[a]) for a in w),
                    )
                )
                if n == 96:
                    break
    start = np.stack(
        [
            replay(cube, cube.solved, [decode_move(w, cube) for w in r["scramble"].split()]).astype(
                "uint8"
            )
            for r in rows
        ]
    )
    lengths = np.array([r["depth"] for r in rows])
    assert all(color_string(s) == r["start"] for s, r in zip(start, rows))
    for r in rows:
        r["paths"] = {}
    runtime = {}
    for name in ("classical_2ply", "linear_lookahead", "search_gnn"):
        model = mean = scale = None
        if name != "classical_2ply":
            ck = torch.load(HERE / f"results/{name}.pt", weights_only=True)
            mean = ck["mean"].numpy()
            scale = ck["scale"].numpy()
            model = (
                LinearLookahead(len(mean)) if name == "linear_lookahead" else SearchGNN(len(mean))
            )
            model.load_state_dict(ck["net"])
            model.eval()
        s = start.copy()
        paths = [[] for _ in rows]
        visited = [{x.tobytes()} for x in s]
        active = np.ones(len(rows), bool)
        expanded = np.zeros(len(rows), int)
        begin = time.perf_counter()
        found = [None] * len(rows)
        for depth in range(int(lengths.max()) + 3):
            for i in np.flatnonzero(active):
                finish = (
                    finish_probe(s[i], lengths[i] + 2 - depth)
                    if probe
                    else goal_table.get(s[i].tobytes())
                )
                if finish is not None and depth + len(finish) <= lengths[i] + 2:
                    path = tuple(paths[i]) + finish
                    assert np.array_equal(replay(cube, start[i], path), cube.solved)
                    found[i] = " ".join(encode_move(cube.moves[a]) for a in path)
                    active[i] = False
                if depth >= lengths[i] + 2:
                    active[i] = False
            ix = np.flatnonzero(active)
            if not len(ix):
                break
            for sub in np.array_split(ix, int(np.ceil(len(ix) / 8))):
                logits = scores(engine, s[sub], name, model, mean, scale)
                order = np.argsort(-logits, axis=1, kind="stable")
                for i, ranked in zip(sub, order):
                    expanded[i] += 1
                    for a in ranked:
                        nxt = s[i, cube.gather[a]]
                        k = nxt.tobytes()
                        if k in visited[i]:
                            continue
                        s[i] = nxt
                        visited[i].add(k)
                        paths[i].append(int(a))
                        break
                    else:
                        active[i] = False
        runtime[name] = time.perf_counter() - begin
        for i, r in enumerate(rows):
            r["paths"][name] = dict(solution=found[i], root_neighborhoods=int(expanded[i]))
        print(
            name,
            [
                (d, sum(x is not None for x, i in zip(found, lengths) if i == d))
                for d in sorted(set(lengths))
            ],
            round(runtime[name], 2),
            flush=True,
        )
    suffix = "_frontier" if probe else ""
    with (HERE / f"results/full_paths{suffix}.jsonl").open("w") as out:
        for r in rows:
            print(json.dumps(r, separators=(",", ":")), file=out)
    (HERE / f"results/rollout_timing{suffix}.json").write_text(json.dumps(runtime, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, default=HERE.parents[2])
    p.add_argument(
        "--probe",
        action="store_true",
        help="check the exact finishing table on the complete two-ply frontier",
    )
    a = p.parse_args()
    evaluate(a.repo.resolve(), a.probe)
