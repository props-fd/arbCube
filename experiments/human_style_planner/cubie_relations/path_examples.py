"""Export solution-sequence examples directly from the archived held-out benchmark."""

import argparse
import json
from pathlib import Path
import numpy as np
from observations import HERE, ROOT
from cube import display


def main(out):
    gold = np.load(out / "backup_trajectory_extra.npz")
    sources = [
        json.loads(s)
        for s in (ROOT / "data/wca_pretraining.jsonl").read_text().splitlines()
    ]
    from engine import from_moves

    examples = []
    # Recover source rows by oriented six-piece state, taking the first archived duplicate.
    by_s = {}
    for row in sources:
        by_s.setdefault(from_moves(row["scramble_moves"]).tobytes(), row)
    for i, st in enumerate(gold["start"]):
        d = int(gold["exact_depth"][i])
        if not (
            gold["back_v_graph_length"][i] == d and gold["back_v_mlp_length"][i] != d
        ):
            continue
        row = by_s[st.tobytes()]
        p = {
            k: display(gold[k][i][gold[k][i] >= 0].tolist())
            for k in ["back_v_graph", "back_v_mlp", "two_ply_rule"]
        }
        examples.append(
            dict(
                id=row["id"],
                scramble=row["scramble"],
                optimal_depth=d,
                opening_sequences=p,
            )
        )
        if len(examples) == 3:
            break
    (out / "examples.json").write_text(json.dumps(examples, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=HERE / "results", type=Path)
    main(p.parse_args().out)
