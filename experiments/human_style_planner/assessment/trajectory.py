"""Independent replay, physical CFOP milestones and a declared regrip proxy.

All inputs are fixed-color-frame face turns. One HTM counts a face quarter/half
turn once. A middle-slice token is represented by its equivalent outer turns.
"""
import itertools
from functools import lru_cache

import numpy as np
from cube_graph import MOVE_NAMES, NORMALS, StickerGraph

BOARD = StickerGraph()
SLOTS = {tuple(p): np.where((BOARD.position == p).all(1))[0] for p in BOARD.position}
CROSS = []
PAIRS = []
for normal in NORMALS:
    edges = [indices for pos,indices in SLOTS.items()
             if len(indices)==2 and np.dot(pos,normal)==1]
    corners = [(np.asarray(pos),indices) for pos,indices in SLOTS.items()
               if len(indices)==3 and np.dot(pos,normal)==1]
    CROSS.append(np.concatenate(edges))
    PAIRS.append([np.r_[indices,SLOTS[tuple(pos-normal)]] for pos,indices in corners])


def ids(moves):
    if isinstance(moves,str):
        moves=moves.split()
    return [MOVE_NAMES.index(x.replace("2'","2")) if isinstance(x,str) else int(x) for x in moves]


def rollout(scramble, solution):
    state=BOARD.goal_color.copy()
    for a in ids(scramble):
        state=state[BOARD._gather[a]]
    path=[state]
    for a in ids(solution):
        state=state[BOARD._gather[a]]
        path.append(state)
    return np.stack(path)


def physical_milestones(states):
    """Earliest ordered cross, nested slots, OLL and solved in a color-neutral frame.

    An algorithm may temporarily break a completed stage between checkpoints.
    Simultaneously completed goals can share an index. This is a structural
    proxy for a staged solution, independent of the planner's own step labels.
    """
    T=len(states)-1
    if not T or not np.array_equal(states[-1],BOARD.goal_color):
        raise ValueError('Expected nonempty complete solve')
    match=states==BOARD.goal_color
    best=None
    for face in range(6):
        cross=match[:,CROSS[face]].all(1)
        slot=np.stack([match[:,indices].all(1) for indices in PAIRS[face]],1)
        upper=match[:,BOARD.goal_color==(face+3)%6].all(1)
        cross_at=int(np.flatnonzero(cross)[0])
        valid=[np.flatnonzero(cross & np.all(slot[:,[j for j in range(4) if mask >> j & 1]],axis=1))
               for mask in range(16)]
        # For equal physical masks, an earlier finish dominates all later finishes.
        # Ties retain the chain with the earlier sum of stage completion times.
        paths={0:(cross_at,)}
        for mask in range(1,16):
            alternatives=[]
            for j in range(4):
                if mask & (1<<j):
                    prefix=paths[mask^(1<<j)]
                    ends=valid[mask]
                    t=int(ends[np.searchsorted(ends,prefix[-1])])
                    alternatives.append(prefix+(t,))
            paths[mask]=min(alternatives,key=lambda x:(x[-1],sum(x),x))
        prefix=paths[15]; ends=np.flatnonzero(cross & slot.all(1) & upper)
        oll=int(ends[np.searchsorted(ends,prefix[-1])]); times=prefix+(oll,)
        early=sum(1-t/T for t in times)/6
        distinctive=len({t for t in times if t<T})
        candidate=(early,distinctive,-face,times)
        if best is None or candidate[:3]>best[:3]:best=candidate
    return dict(milestone_progress=best[0],distinct_early_stages=best[1],
                cross_face='URFDLB'[-best[2]],milestone_turns=list(best[3]))


@lru_cache(maxsize=1)
def grips():
    matrices=[]
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([-1,1],repeat=3):
            R=np.eye(3,dtype=int)[list(perm)]*np.array(signs)[:,None]
            if round(np.linalg.det(R))==1: matrices.append(R)
    mats={tuple(R.flat):i for i,R in enumerate(matrices)}
    dist=np.full((24,24),99,dtype=np.int16); np.fill_diagonal(dist,0)
    for i,R in enumerate(matrices):
        for S in matrices:
            if np.trace(S)==1: dist[i,mats[tuple((R@S).flat)]]=1
    for k in range(24): dist=np.minimum(dist,dist[:,k,None]+dist[k,None,:])
    accessible=np.stack([[tuple(R@n) not in {(0,-1,0),(0,0,-1)} for n in NORMALS] for R in matrices])
    return dist,accessible


def ergonomics(solution):
    """Minimum quarter-turn whole-cube reorientations for no B/D turns; free starting grip."""
    turns=np.asarray(ids(solution),dtype=int)
    face=turns//3;distance,access=grips()
    costs=np.zeros(24,dtype=int)
    for f in face:
        costs=(costs[:,None]+distance).min(axis=0)
        costs[~access[:,f]]=100000
    awkward=(~access[:,face]).sum(axis=1)
    return dict(htm=len(turns),bd_fixed=int(np.isin(face,[3,5]).sum()),
                bd_best_fixed_grip=int(awkward.min()),reorientation_proxy=int(costs.min()))


def evaluate(scramble,solution):
    states=rollout(scramble,solution)
    solved=bool(np.array_equal(states[-1],BOARD.goal_color))
    result={'solved':solved,**ergonomics(solution)}
    if solved and len(states)>1:
        result.update(physical_milestones(states))
    return result
