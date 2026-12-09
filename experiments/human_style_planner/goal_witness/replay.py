"""Replay the chosen cross-and-first-pair goals and verify every solved sticker."""

import argparse
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent


def main(a):
    sys.path.insert(0, str(a.goal_code))
    from evaluate_choices import full

    result = np.load(a.out / "official_choices.npz")
    names = [k for k in result.files if k not in ("d", "ids", "competitions")]
    np.savez_compressed(
        a.out / "decisions-official.npz",
        ids=result["ids"],
        oracle_lengths=result["d"],
        **{k: result[k] for k in names},
    )
    full(a.out, None)
    (a.out / "decisions-official.npz").unlink()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--goal-code", type=Path, default=HERE.parent / "goal_choice")
    p.add_argument("--out", type=Path, default=HERE / "results")
    main(p.parse_args())
