"""Wall-clock-oriented classical controls for full 4D solutions."""

import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np

from features import Featurizer
from oracle import Oracle
from rollout import FrontierFinish, classical_square, table

HERE = Path(__file__).resolve().parent


def run(repo):
    sys.path.insert(0, str(repo / "experiments/dimension_transfer/solutions"))
    from puzzle import load_engine, decode_move, encode_move, replay

    cube = load_engine(repo / "cubetransfer.zip")("3333")
    eng = Featurizer(cube)
    data = [
        json.loads(line)
        for line in (HERE / "results/full_paths_frontier.jsonl").read_text().splitlines()
    ]
    starts = np.stack(
        [
            replay(cube, cube.solved, [decode_move(w, cube) for w in r["scramble"].split()]).astype(
                "uint8"
            )
            for r in data
        ]
    )
    t = time.perf_counter()
    finish = FrontierFinish(cube, table(cube, 3))
    table_time = time.perf_counter() - t
    t = time.perf_counter()
    exact = Oracle(cube)
    setup = time.perf_counter() - t
    times = {}
    extra = [{} for r in data]
    for method in ("exact_depth6", "classical_width2"):
        t = time.perf_counter()
        if method == "exact_depth6":
            # No true distance, scramble or axis witness supplied to this solver.
            # The fixed radius-3+3 search certifies every prefix on any success.
            for i, state in enumerate(starts):
                s = state.copy()
                d, good = exact.label(s, 6)
                path = [] if d <= 6 else None
                while path is not None and d:
                    action = int(np.flatnonzero(good)[0])
                    path.append(action)
                    s = s[cube.gather[action]]
                    if d == 1:
                        break
                    result, good = exact.label(s, d - 1)
                    assert result == d - 1
                    d = result
                if path is not None:
                    assert cube.is_solved(replay(cube, state, path))
                extra[i][method] = (
                    None if path is None else " ".join(encode_move(cube.moves[a]) for a in path)
                )
        else:
            for off in range(0, len(data), 8):
                ids = list(range(off, min(off + 8, len(data))))
                frontier = {i: [(starts[i], ())] for i in ids}
                seen = {i: {starts[i].tobytes()} for i in ids}
                for i in ids:
                    extra[i][method] = None
                for depth in range(14):
                    pending = []
                    alive = {}
                    for i, beam in frontier.items():
                        budget = data[i]["depth"] + 2 - depth
                        done = False
                        for s, path in beam:
                            final = finish(s, budget)
                            if final is not None:
                                p = path + final
                                assert cube.is_solved(replay(cube, starts[i], p))
                                extra[i][method] = " ".join(encode_move(cube.moves[a]) for a in p)
                                done = True
                                break
                        if not done and budget > 0:
                            alive[i] = []
                            pending.extend((i, s, path) for s, path in beam)
                    if not pending:
                        break
                    vals = classical_square(eng, np.stack([s for i, s, p in pending]))
                    for j, (i, s, path) in enumerate(pending):
                        # Stable within-score tie break by parent and canonical move index.
                        alive[i].extend((-int(v), j, a) for a, v in enumerate(vals[j]))
                    frontier = {}
                    for i, trials in alive.items():
                        kept = []
                        for cost, j, a in sorted(trials):
                            _, s, p = pending[j]
                            new = s[cube.gather[a]]
                            key = new.tobytes()
                            if key not in seen[i]:
                                seen[i].add(key)
                                kept.append((new, p + (a,)))
                                if len(kept) == 2:
                                    break
                        if kept:
                            frontier[i] = kept
        times[method] = time.perf_counter() - t
        print(
            method,
            times[method],
            [
                (
                    d,
                    sum(
                        extra[i][method] is not None for i, r in enumerate(data) if r["depth"] == d
                    ),
                )
                for d in (4, 5, 6, 7, 9, 11)
            ],
            flush=True,
        )
    with (HERE / "results/classical_paths.jsonl").open("w") as out:
        for r, v in zip(data, extra):
            print(
                json.dumps(
                    dict(
                        depth=r["depth"],
                        case=r["case"],
                        cohort=r["cohort"],
                        start=r["start"],
                        scramble=r["scramble"],
                        paths=v,
                    ),
                    separators=(",", ":"),
                ),
                file=out,
            )
    (HERE / "results/classical_timing.json").write_text(
        json.dumps(
            dict(seconds=times, goal_table_setup=table_time, oracle_compilation_and_setup=setup),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, default=HERE.parents[2])
    run(p.parse_args().repo.resolve())
