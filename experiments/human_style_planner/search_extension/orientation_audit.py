"""Check every held frame and move against the human trajectory parser's permutations."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "solver"))
from cube import ALIGN, FACES, HOLDS
from planner import viewed, walk
from data.cube_graph import PERMS


def check():
    # Unique sticker IDs expose any misplaced facelet even when colors coincide.
    state = np.arange(54, dtype=np.uint8)
    examples = 0
    for face in FACES:
        for action in range(18):
            path = walk(state, (action,))
            observations, actions, endpoint = viewed(path, face, include_hold=True)
            current = state
            for recorded, token in zip(observations, actions):
                np.testing.assert_array_equal(current, recorded)
                current = current[PERMS[token]]
            np.testing.assert_array_equal(current, endpoint)
            q, _ = ALIGN[face]
            np.testing.assert_array_equal(endpoint[4::9], path[-1][q][4::9])
            assert len(actions) == 1 + bool(HOLDS[face])
            examples += 1
    return examples


if __name__ == "__main__":
    print(f"{check()} held-frame/action combinations matched every human-parser step.")
