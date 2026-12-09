"""Generate the larger evaluation split, before fitting its target weights."""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
sys.path.insert(0, str(STUDY))
from solve.full_solve import Cube, apply_forward, build_goal, digest, rows

SIZES = (2, 3, 4, 5)
LENGTHS = (4, 6, 10)
COUNT = 128
DATA = HERE / "eval_data"


def previous_ids(size):
    ids = set((STUDY / "models/results" / f"target_{size}_ids.txt").read_text().splitlines())
    for split in ("pilot", "test"):
        ids.update(r["state_sha256"] for r in rows(STUDY / "solve/results" / f"{split}_{size}.jsonl"))
    return ids


def build(size):
    """Keep fresh unique scrambles with all axes displaced, outside the finishing table."""
    cube = Cube(size, 4)
    goal = build_goal(cube)
    seen = previous_ids(size)
    cases = []
    for length in LENGTHS:
        rng = np.random.default_rng([98710451, size, length])
        count = 0
        while count < COUNT:
            word = []
            while len(word) < length:
                action = int(rng.integers(cube.M))
                if not word or action != cube.inv[word[-1]]:
                    word.append(action)
            state = apply_forward(cube, cube.solved, word)
            changed = state != cube.solved
            if state.tobytes() in goal or len(np.unique(state[changed] // 2)) != 4:
                continue
            key = digest(state)
            if key in seen:
                continue
            seen.add(key)
            count += 1
            cases.append({"size": size, "case": count, "walk": length, "state_sha256": key,
                          "scramble": [cube.tokens[a] for a in word]})
    DATA.mkdir(exist_ok=True)
    (DATA / f"cases_{size}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in cases))
    ids = DATA / f"test_ids_{size}.txt"
    pending = ids.with_suffix(".part")
    pending.write_text("".join(r["state_sha256"] + "\n" for r in cases))
    pending.replace(ids)
    print(size, len(cases), flush=True)


if __name__ == "__main__":
    for side in SIZES:
        build(side)
