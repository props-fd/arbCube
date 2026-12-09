"""Compare against every predeclared hand-score family on the fixed final holdout."""

import argparse
from collections import defaultdict
import json
import numpy as np
import torch
from compact import CompactSearch
from timed import HERE, ROOT, engine


def run(root):
    cube = engine(root)("3333")
    from puzzle import decode_move, encode_move, replay, color_string

    torch.set_num_threads(1)
    planner = CompactSearch(cube)
    val = json.loads((HERE / "results/compact_budget_selection.json").read_text())
    specs = {
        m: tuple(
            min(
                (r for r in val["validation"] if r["spec"][0] == m),
                key=lambda v: (-v["solved"], v["cpu"]),
            )["spec"]
        )
        for m in planner.cost
    }
    specs.update({m: tuple(val["chosen"][m]) for m in ("learned", "source3")})
    rng = np.random.default_rng(7248951)
    for v in specs.values():
        planner.solve(
            cube.walks(1, 9, np.random.default_rng(11))[0][0, -1].astype("uint8"), v, 11, 0.12
        )
    y = defaultdict(list)
    with (HERE / "results/alternative_hand_paths.jsonl").open("w") as f:
        for line in (HERE / "results/replication_paths.jsonl").read_text().splitlines():
            case = json.loads(line)
            state = replay(
                cube, cube.solved, [decode_move(a, cube) for a in case["scramble"].split()]
            ).astype("uint8")
            assert color_string(state) == case["start"]
            methods = {}
            for name in rng.permutation(list(specs)):
                path, n, elapsed = planner.solve(state, specs[name], case["walk"] + 2)
                if path is not None:
                    assert np.array_equal(replay(cube, state, path), cube.solved)
                methods[name] = dict(
                    solution=None
                    if path is None
                    else " ".join(encode_move(cube.moves[a]) for a in path),
                    expanded=n,
                    cpu=elapsed,
                )
                y[name].append(path is not None)
            case["methods"] = methods
            print(json.dumps(case), file=f)
    groups = list(planner.cost)
    mat = np.array([y[m] for m in groups]).reshape(len(groups), 3, 128)
    idx = rng.integers(128, size=(10000, 3, 128))
    estimates = {}
    for model in ("source3", "learned"):
        z = np.array(y[model]).reshape(3, 128)
        value = z.mean() - mat.mean((1, 2)).max()
        boot = z[np.arange(3)[None, :, None], idx].mean((1, 2)) - mat[
            :, np.arange(3)[None, :, None], idx
        ].mean((2, 3)).max(0)
        estimates[model] = [value, *np.quantile(boot, [0.0125, 0.9875])]
    result = dict(
        settings=specs,
        counts={m: sum(v) for m, v in y.items()},
        against_best_in_hindsight=estimates,
    )
    (HERE / "results/alternative_hand.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=ROOT)
    run(p.parse_args().repo.resolve())
