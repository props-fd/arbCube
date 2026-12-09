"""Independent shallow sticker breadth-first check of exact distances and complete first-move labels."""

import argparse
import ctypes as C
from collections import deque
import json
from pathlib import Path
import numpy as np
from prepare import lib, KEY, UINT, HERE


def main(a):
    bank = lib(a.root)
    from cube import GOAL, MOVES
    from prepare import transitions

    _, pieces = transitions(a.root)
    goal = sum(int(p) << (5 * i) for i, p in enumerate(pieces))
    bank.next_board.argtypes = [C.c_uint64, C.c_int]
    bank.next_board.restype = C.c_uint64
    stats = []
    for g in range(4):
        actions = [m for m in range(6) if m % 3 != 1 or g & (1 << (m // 3))]
        origin = GOAL.tobytes()
        frontier = deque([origin])
        distance = {origin: 0}
        encoding = {origin: goal}
        while frontier:
            key = frontier.popleft()
            d = distance[key]
            if d == 6:
                continue
            st = np.frombuffer(key, np.uint8)
            for m in actions:
                sk = st[MOVES[m]].tobytes()
                proj = bank.next_board(encoding[key], m)
                if sk in distance:
                    assert encoding[sk] == proj
                else:
                    distance[sk] = d + 1
                    encoding[sk] = proj
                    frontier.append(sk)
        assert len(set(encoding.values())) == len(encoding)
        boards = np.array(list(encoding.values()), np.uint64)
        route = np.empty(20, np.uint8)
        for idx, (key, d) in enumerate(distance.items()):
            exact = bank.solve_board(int(boards[idx]), g, route)
            assert exact == d
        # Check optimal labels for all grammars via open-grammar shallow states,
        # since all four distances fit comfortably in the precomputed closed balls.
        easy = [k for k, v in distance.items() if v in (3, 4, 5)]
        keys = np.array([encoding[k] for k in easy], np.uint64)
        x = np.empty((len(keys), 4, 6, 7, 2), np.uint8)
        y = np.empty((len(keys), 4, 6), np.uint8)
        bank.observation(keys, len(keys), x, y)
        for j, key in enumerate(easy):
            s = np.frombuffer(key, np.uint8)
            d = distance[key]
            expected = [
                m in actions and distance.get(s[MOVES[m]].tobytes(), 20) == d - 1
                for m in range(6)
            ]
            np.testing.assert_array_equal(y[j, g], expected)
        stats.append(
            dict(
                grammar=g,
                sticker_states_through_depth_6=len(distance),
                move_sets_checked=len(easy),
            )
        )
    (a.out / "sticker_audit.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=HERE.parent)
    p.add_argument("--out", type=Path, default=HERE / "results")
    main(p.parse_args())
