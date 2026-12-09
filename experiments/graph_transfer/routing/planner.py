"""Full-state search driven by the predicted copy edges of the action graph."""

import numpy as np


def goal_table(goal, gather):
    """Enumerate two predecessor layers by inverting predicted bijections."""
    if not np.all(np.sort(gather, axis=1) == np.arange(len(goal))):
        raise ValueError("a target action is not a permutation")
    inverse = np.argsort(gather, axis=1)
    table = {goal.tobytes(): ()}
    frontier = [(goal, ())]
    for _ in range(2):
        following = []
        for state, suffix in frontier:
            for action, pred in enumerate(state[inverse]):
                key = pred.tobytes()
                if key not in table:
                    path = (action,) + suffix
                    table[key] = path
                    following.append((pred, path))
        frontier = following
    return table


def plan(start, goal, gather, table, width=16, cap=8):
    """Find a word in the learned model. The planner receives no reference engine."""
    frontier = start[None]
    paths = [()]
    seen = {start.tobytes()}
    count = 0
    for depth in range(cap + 1):
        for state, path in zip(frontier, paths):
            suffix = table.get(state.tobytes())
            if suffix is not None and depth + len(suffix) <= cap:
                return path + suffix, count
        if depth == cap:
            break
        children = frontier[:, gather].reshape(-1, len(goal))
        score = (children == goal).sum(axis=1)
        order = np.argsort(-score, kind="stable")
        indices, following = [], []
        for k in order:
            key = children[k].tobytes()
            if key in seen:
                continue
            seen.add(key)
            parent, move = divmod(int(k), len(gather))
            following.append(paths[parent] + (move,))
            indices.append(k)
            if len(following) == width:
                break
        count += len(frontier)
        if not indices:
            break
        frontier, paths = children[indices], following
    return None, count
