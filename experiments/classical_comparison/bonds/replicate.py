"""Fresh timed confirmation of locked scalar and nonlinear policies."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import torch
from compact import CompactSearch
from train import engine, key, HERE, ROOT


def run(root):
    Cube = engine(root)
    from puzzle import replay, sample, encode_move, color_string

    torch.set_num_threads(1)
    cube = Cube("3333")
    planner = CompactSearch(cube)
    choice = json.loads((HERE / "results/compact_budget_selection.json").read_text())
    candidates = choice["validation"]
    selected = {k: tuple(v) for k, v in choice["chosen"].items()}

    def pick(names):
        v = min(
            (r for r in candidates if r["spec"][0] in names), key=lambda r: (-r["solved"], r["cpu"])
        )
        return tuple(v["spec"])

    for d in (3, 4):
        selected[f"nonlinear_{d}d"] = pick({f"{d}d_graph", f"{d}d_compact8"})
    selected["other_hand"] = pick({"hand"})
    selected["pair_pdb"] = pick({"pair"})
    specs = list(dict.fromkeys(selected.values()))
    for spec in specs:
        planner.solve(
            cube.walks(1, 9, np.random.default_rng(87))[0][0, -1].astype("uint8"), spec, 11, 0.1
        )
    seen = set((HERE / "results/fitting_ids_4d.txt").read_text().split())
    for suite in ("val", "test", "confirmation", "timed", "compact_budget"):
        p = HERE / "results" / f"{suite}_paths.jsonl"
        for line in p.read_text().splitlines():
            r = json.loads(line)
            seen.add(key(np.array(["aAbBcCdD".index(ch) for ch in r["start"]], dtype="uint8")))
    rng = np.random.default_rng(831732)
    table = defaultdict(list)
    cpus = defaultdict(list)

    def words(ids):
        return " ".join(encode_move(cube.moves[i]) for i in ids)

    with (HERE / "results/replication_paths.jsonl").open("w") as f:
        for depth in (8, 10, 12):
            n = 0
            for state, ids in sample(cube, depth, 180, 57183021):
                state = state.astype("uint8")
                k = key(state)
                if k in seen:
                    continue
                seen.add(k)
                assert np.array_equal(replay(cube, cube.solved, ids), state)
                answers = {}
                for j in rng.permutation(len(specs)):
                    spec = specs[j]
                    path, expanded, cpu = planner.solve(state, spec, depth + 2)
                    if path is not None:
                        assert np.array_equal(replay(cube, state, path), cube.solved)
                    answers[spec] = dict(
                        solution=words(path) if path is not None else None,
                        cpu=cpu,
                        expanded=expanded,
                    )
                methods = {k: answers[v] for k, v in selected.items()}
                for k, m in methods.items():
                    table[k].append(m["solution"] is not None)
                    cpus[k].append(m["cpu"])
                print(
                    json.dumps(
                        dict(
                            case=n + 1,
                            walk=depth,
                            scramble=words(ids),
                            start=color_string(state),
                            methods=methods,
                        )
                    ),
                    file=f,
                )
                n += 1
                if n == 128:
                    break
            assert n == 128
            print(depth, flush=True)
    ix = rng.integers(128, size=(20000, 3, 128))
    contrasts = {}
    for name, other in [(k, "classic") for k in table] + [("learned", "context_free")]:
        diff = (np.array(table[name], dtype=float) - np.array(table[other], dtype=float)).reshape(
            3, 128
        )
        boot = diff[np.arange(3)[None, :, None], ix].mean((1, 2))
        contrasts[f"{name}-{other}"] = [diff.mean(), *np.quantile(boot, [0.0125, 0.9875])]
    summary = dict(
        selected=selected,
        by_depth={k: np.array(v).reshape(3, 128).sum(1).tolist() for k, v in table.items()},
        contrasts=contrasts,
        total_cpu_seconds={k: sum(v) for k, v in cpus.items()},
    )
    (HERE / "results/replication_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["by_depth"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=ROOT)
    run(p.parse_args().repo.resolve())
