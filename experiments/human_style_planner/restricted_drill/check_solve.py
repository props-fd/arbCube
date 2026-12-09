"""Exercise the shipped CLI through complete independent sticker replays and error messages."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np

HERE = Path(__file__).resolve().parent


def main(root):
    sys.path.insert(0, str(root / "solver"))
    from cube import GOAL, apply, parse

    exe = [sys.executable, str(HERE / "solve.py"), "--root", str(root)]
    cases = [
        ("", "quarter", "already_solved", 0),
        ("R2", "quarter", "exact_endgame", 2),
        ("R U R' U2 R' U R U R2 U2", "u-half", "graph_assisted_beam", 11),
        ("U R' U R U2 R U' R U R' U", "u-half", "exact_fallback_table", 11),
        ("R U R U R U R U R U R U R U R U R U", "quarter", "exact_fallback_search", 18),
    ]
    rows = []
    for word, gram, method, d in cases:
        result = subprocess.run(
            [*exe, word, "--grammar", gram], capture_output=True, text=True, check=True
        )
        z = json.loads(result.stdout)
        assert z["verified_all_54_stickers"]
        assert all(m in z["legal_commands"] for m in z["solution"].split())
        assert np.array_equal(apply(GOAL, parse(word) + parse(z["solution"])), GOAL)
        if method is not None:
            assert z["method"] == method
        if d is not None:
            assert z["commands"] == d and z["shortest"] is True
        rows.append(z)
    for word in ("F U", "R3", "UR"):
        result = subprocess.run([*exe, word], capture_output=True, text=True)
        assert result.returncode == 2 and "Invalid move" in result.stderr
    print(
        json.dumps(
            {"examples": rows, "invalid_moves_rejected": ["F U", "R3", "UR"]}, indent=2
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE.parent)
    main(p.parse_args().root)
