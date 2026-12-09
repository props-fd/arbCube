"""Return complete sticker-verified cube plans from the greedy color-fixed extended-cross policies."""

import argparse
import json
from pathlib import Path
import numpy as np
from observations import HERE, ROOT
from cube import GOAL, apply, parse, display
from engine import replay_stickers
from planner import Oracle, PolicyScore, search


def main(a):
    rows = [
        json.loads(x)
        for x in (ROOT / "data/wca_benchmark.jsonl").read_text().splitlines()
    ]
    arc = np.load(a.out / (a.prefix + "trajectory_official.npz"))
    search_reference = [
        json.loads(l)["methods"]["v_graph"]
        for l in (a.out / "value_full_plans.jsonl").read_text().splitlines()
    ]
    methods = [k for k in arc if k.endswith("_length")]
    records = []
    summary = {}
    memo = {}
    oracle = Oracle()
    try:
        for j, idx in enumerate(arc["index"]):
            r = rows[idx]
            scr = r["scramble_moves"]
            methods_for_row = {}
            for key in methods:
                m = key[:-7]
                length = int(arc[key][j])
                if length >= 0:
                    prefix = tuple(int(v) for v in arc[m][j, :length])
                else:
                    prefix = parse(search_reference[idx]["prefix"])
                assert replay_stickers(scr + list(prefix))
                cachekey = (idx, prefix)
                if cachekey not in memo:
                    tail = search(
                        tuple(scr) + prefix,
                        oracle,
                        PolicyScore(),
                        rule=True,
                        beam=1,
                        variants=1,
                        fixed_cross="D",
                    )["moves"]
                    seq = list(prefix) + tail
                    assert np.array_equal(apply(GOAL, scr + seq), GOAL)
                    memo[cachekey] = dict(
                        prefix=display(prefix),
                        solution=display(seq),
                        turns=len(seq),
                        verified=True,
                    )
                methods_for_row[m] = dict(
                    greedy_completed=length >= 0,
                    greedy_opening_turns=length,
                    **memo[cachekey],
                )
            records.append(
                dict(id=r["id"], scramble=r["scramble"], methods=methods_for_row)
            )
    finally:
        oracle.close()
    for key in methods:
        m = key[:-7]
        z = [r["methods"][m] for r in records]
        summary[m] = dict(
            solved=len(z),
            greedy_completed=sum(row["greedy_completed"] for row in z),
            mean_full_turns=float(np.mean([row["turns"] for row in z])),
            mean_full_turns_greedy_completed=float(
                np.mean([row["turns"] for row in z if row["greedy_completed"]])
            ),
        )
    (a.out / (a.prefix + "greedy_full.jsonl")).write_text(
        "".join(json.dumps(r, separators=(",", ":")) + "\n" for r in records)
    )
    (a.out / (a.prefix + "greedy_full.json")).write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--prefix", default="")
    main(p.parse_args())
