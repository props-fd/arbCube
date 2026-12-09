"""Check exact-shell labels independently with destination permutations and a depth-two table."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np


def successors(state, cube):
    # Original generator convention maps sticker i to destination perm[a, i].
    rows = np.empty((cube.M, len(state)), np.uint8)
    rows[np.arange(cube.M)[:, None], cube.perm] = state
    return rows


def audit(cube, path):
    solved = cube.solved.astype(np.uint8)
    near = {solved.tobytes(): 0}
    for a in successors(solved, cube):
        near[a.tobytes()] = 1
    for a in successors(solved, cube):
        for b in successors(a, cube):
            near.setdefault(b.tobytes(), 2)

    def within(state, k):
        if k < 3:
            return near.get(state.tobytes(), 4) <= k
        return any(row.tobytes() in near for row in successors(state, cube))

    rng = np.random.default_rng(8843)
    with np.load(path) as data:
        x, depths, good = data["states"], data["depths"], data["good"]
        if len(set(row.tobytes() for row in x)) != len(x):
            raise AssertionError("duplicate starts")
        checked = []
        for depth in range(1, 5):
            ids = np.flatnonzero(depths == depth)
            ids = rng.choice(ids, min(64, len(ids)), replace=False)
            for k in ids:
                options = np.array([within(s, depth - 1) for s in successors(x[k], cube)])
                if within(x[k], depth - 1) or not options.any() or not np.array_equal(options, good[k]):
                    raise AssertionError((cube.name, k, depth))
            checked.append(len(ids))
    return dict(starts_checked_by_depth=checked, action_labels_checked=sum(checked) * cube.M,
                npz_sha256=hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", required=True, type=Path)
    p.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    a = p.parse_args()
    sys.path.insert(0, str(a.archive.resolve()) + "/cubetransfer")
    from cube import Cube
    result = {s: audit(Cube(s), a.output / f"{s}.npz") for s in ("333", "3333")}
    (a.output / "audit.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)
