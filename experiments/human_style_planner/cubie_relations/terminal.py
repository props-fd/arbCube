"""Detect any legal goal already visible inside a policy's forward-search horizon."""

from functools import lru_cache
import numpy as np
from observations import GOAL_S, TRANS

DIGIT = 24 ** np.arange(6)


def key(s):
    return int(s @ DIGIT)


@lru_cache(maxsize=3)
def near_goal(horizon):
    # Equivalent to checking the visible successors on each invocation. Cache the
    # small goal neighborhood so hundreds of trajectories can reuse the check.
    d = {key(GOAL_S): 0}
    front = [GOAL_S]
    for depth in range(1, horizon + 1):
        new = []
        for st in front:
            for child in TRANS[np.arange(6), np.arange(18)[:, None], st[None, :]]:
                k = key(child)
                if k not in d:
                    d[k] = depth
                    new.append(child)
        front = new
    return d


def visible_finish(st, previous, seen, horizon):
    distances = near_goal(horizon)
    if key(st) not in distances:
        return None

    def dfs(current, left, prev):
        if np.array_equal(current, GOAL_S):
            return ()
        if not left or distances.get(key(current), left + 1) > left:
            return None
        children = TRANS[np.arange(6), np.arange(18)[:, None], current[None, :]]
        for m, child in enumerate(children):
            ck = key(child)
            if m // 3 == prev or ck in seen or distances.get(ck, left) > left - 1:
                continue
            seen.add(ck)
            tail = dfs(child, left - 1, m // 3)
            seen.remove(ck)
            if tail is not None:
                return (m,) + tail
        return None

    for length in range(distances[key(st)], horizon + 1):
        seq = dfs(st, length, previous)
        if seq is not None:
            return seq
    return None
