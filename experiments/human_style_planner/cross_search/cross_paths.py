"""Generate short cross solutions from exact distances for four oriented edges.

The position of one distinguished sticker uniquely determines the position and
flip of its edge. Four labeled edges therefore use four base-24 digits. Only
190,080 of the resulting 331,776 keys can occur together.
"""
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solver"))
from cube import FACES, GOAL, MOVES, TILES, apply
from planner import Oracle

EDGE_SLOTS = np.array([i for i,(p,_) in enumerate(TILES) if np.count_nonzero(p) == 2])
LOC = np.full(54, -1, dtype=int)
LOC[EDGE_SLOTS] = np.arange(24)
# MOVES is a gather permutation. Invert it to follow a labeled sticker.
TRANSITIONS = LOC[np.argsort(MOVES, axis=1)[:, EDGE_SLOTS]]
PLACE = 24 ** np.arange(4, dtype=np.int32)
KEYS = 24 ** 4
GOALS = np.stack([LOC[EDGE_SLOTS[GOAL[EDGE_SLOTS] == i]] for i in range(6)])


def new_key(digits):
    return digits @ PLACE


@lru_cache(maxsize=1)
def distance_tables():
    # All 18 moves have inverses in this metric. BFS from the goal gives
    # the exact number of remaining face turns to complete a cross.
    keys = np.arange(KEYS, dtype=np.int32)
    digits = (keys[:,None] // PLACE) % 24
    nxt = np.stack([new_key(move[digits]).astype(np.int32) for move in TRANSITIONS], axis=1)
    dist = np.full((6,KEYS),255,dtype=np.uint8)
    for face, digits in enumerate(GOALS):
        frontier = np.array([new_key(digits)])
        d = 0
        dist[face, frontier] = d
        while len(frontier):
            children = nxt[frontier].ravel()
            frontier = np.unique(children[dist[face,children] == 255])
            d += 1
            dist[face,frontier] = d
        assert np.count_nonzero(dist[face] != 255) == 190080
    return nxt, dist


def candidates(scramble, face, max_paths=4):
    """Offer shortest completions for distinct first turns, within one turn of optimal."""
    nxt, all_dist = distance_tables()
    face_id = FACES.index(face)
    digits = GOALS[face_id]
    for move in scramble:
        digits = TRANSITIONS[move,digits]
    key = new_key(digits)
    dist = all_dist[face_id]
    best = int(dist[key])
    if best == 0:
        return [()]
    next_keys = nxt[key]
    first = [int(i) for i in np.argsort(dist[next_keys], kind="stable") if dist[next_keys[i]] <= best]
    # Round-robin across equally short openings using a state-based deterministic tie break.
    first.sort(key=lambda a: (int(dist[next_keys[a]]), (a-int(key)) % 18))
    result=[]
    for i in first[:max_paths]:
        current = next_keys[i]
        path = [i]
        while dist[current]:
            options = np.flatnonzero(dist[nxt[current]] == int(dist[current])-1)
            permitted = [int(m) for m in options if m//3 != path[-1]//3]
            if not permitted:
                break
            chosen = permitted[int(current) % len(permitted)]
            path.append(chosen)
            current = nxt[current,chosen]
        if dist[current] == 0:
            result.append(tuple(path))
    assert result and len(result[0]) == best
    return result


class CrossOracle(Oracle):
    """Keep the common legal-stage generator and add verified short openings."""
    def __init__(self):
        distance_tables()
        super().__init__()

    def many(self,queries):
        rows = super().many(queries)
        for req, offers in zip(queries,rows):
            if req["kind"] == "cross":
                seen = {tuple(opt["moves"]) for opt in offers}
                for moves in candidates(req["path"], req["cross"]):
                    if moves not in seen:
                        offers.append({"kind":"cross","moves":list(moves)})
        return rows
