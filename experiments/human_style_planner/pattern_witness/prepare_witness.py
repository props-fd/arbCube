"""Extend the training sample, holding out all official competition states."""

import argparse
import json
import numpy as np
from bank import ROOT, open_bank, features
from engine import build, from_moves, TRANS, GOAL_S
from prepare import label


def random_states(n, rng):
    s = np.tile(GOAL_S, (n, 1))
    length = rng.integers(7, 28, size=n)
    for j in range(27):
        change = length > j
        moves = rng.integers(18, size=change.sum())
        s[change] = TRANS[np.arange(6)[None, :], moves[:, None], s[change]]
    return s


def main(cache, base, n):
    bank = open_bank(cache)
    engine = build()
    held = set()
    sets = {}
    for name in ["validation", "official", "train"]:
        d = np.load(base / f"{name}.npz")
        good = d["d"] > 0
        sets[name] = [d[k][good] for k in ["s", "y", "d"]]
        held.update(s.tobytes() for s in d["s"])
    official = []
    ids = []
    competitions = []
    for line in (ROOT / "data/wca_pretraining.jsonl").read_text().splitlines():
        row = json.loads(line)
        s = from_moves(row["scramble_moves"])
        if s.tobytes() not in held:
            held.add(s.tobytes())
            official.append(s)
            ids.append(row["id"])
            competitions.append(row["competition_id"])
    assert len(official) == 6492
    extra = label(engine, official)
    sets["extra"] = [extra[k] for k in ["s", "y", "d"]]
    np.savez_compressed(cache / "meta.npz", ids=ids, competitions=competitions)
    rng = np.random.default_rng(338092)
    new = []
    while len(new) < n:
        for s in random_states(min(25000, n - len(new) + 150), rng):
            if s.tobytes() not in held and (s != GOAL_S).any():
                held.add(s.tobytes())
                new.append(s)
                if len(new) == n:
                    break
    for name, (s, y, d) in sets.items():
        np.save(cache / f"{name}-x.npy", features(bank, s))
        np.savez_compressed(cache / f"{name}-labels.npz", s=s, y=y, d=d)
        print(name, len(s), flush=True)
    if n:
        extra = label(engine, new)
        np.save(cache / "additional-x.npy", features(bank, new))
        np.savez_compressed(
            cache / "additional-labels.npz", **{k: extra[k] for k in ("s", "d", "y")}
        )
        print("additional", n, flush=True)


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--additional", type=int, default=130000)
    a = p.parse_args()
    main(a.cache, a.base, a.additional)
