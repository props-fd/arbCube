"""Stage-guided beam search over legal CFOP macros and verified instruction compilation."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import numpy as np
from cube import (
    ALIGN,
    FACES,
    GOAL,
    HOLDS,
    MOVES,
    align,
    apply,
    display,
    facts,
    ollcase,
    pairname,
    pllcase,
    relative,
)

HERE = Path(__file__).resolve().parent
STAGES = ("cross", "pair", "pair", "pair", "pair", "oll", "pll")


@dataclass
class Branch:
    cross: str
    state: np.ndarray
    moves: tuple
    stages: list
    nll: float = 0.0
    remaining: float = 0.0
    stage_nll: float = 0.0


class Oracle:
    def __init__(self):
        self.p = subprocess.Popen(
            ["node", str(HERE / "oracle.cjs")],
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            bufsize=1,
        )

    def many(self, queries):
        self.p.stdin.write(json.dumps(queries) + "\n")
        self.p.stdin.flush()
        result = json.loads(self.p.stdout.readline())
        if isinstance(result, dict):
            raise RuntimeError(result["error"])
        return result

    def close(self):
        self.p.stdin.close()
        self.p.wait()


class PolicyScore:
    def __init__(self, checkpoint=None):
        self.cache = {}
        self.model = None
        self.history = False
        if checkpoint is not None:
            sys.path.insert(0, str(HERE.parent / "model"))
            from policy import load_policy, predict
            import torch

            self.history = (
                "use_edges"
                in torch.load(checkpoint, map_location="cpu", weights_only=True)[
                    "config"
                ]
            )
            if self.history:
                from history_policy import open_history_policy, predict_history

                self.model = open_history_policy(checkpoint)
                self.predict = predict_history
            else:
                self.model = load_policy(checkpoint)
                self.predict = predict

    def add(self, states):
        if self.history:
            self.assess([([s], (0,), s, (27, 27)) for s in states])
            return
        keys = {s.tobytes(): s for s in states if s.tobytes() not in self.cache}
        if not keys:
            return
        ordered = list(keys)
        items = np.stack([keys[k] for k in ordered])
        if self.model is None:
            # Used only for rule / length-only baselines and the replay self-check.
            for k in ordered:
                self.cache[k] = (np.zeros(27), 0.0, np.zeros(7))
            return
        for i in range(0, len(ordered), 128):
            logits, stage, remaining = self.predict(items[i : i + 128], self.model)
            neglog = np.logaddexp.reduce(logits, axis=1)[:, None] - logits
            stagecost = np.logaddexp.reduce(stage, axis=1)[:, None] - stage
            for k, log, d, st in zip(
                ordered[i : i + 128], neglog, remaining.reshape(-1), stagecost
            ):
                self.cache[k] = (log, float(d), st)

    def assess(self, walks):
        if not self.history:
            plain = [w[:3] for w in walks]
            self.add([s for seq, _, end in plain for s in [*seq, end]])
            return [
                (
                    sum(float(self.cache[s.tobytes()][0][m]) for s, m in zip(seq, mv)),
                    self.cache[end.tobytes()][1],
                    sum(float(self.cache[s.tobytes()][2][w[4]]) for s in seq)
                    if len(w) > 4
                    else 0.0,
                )
                for (seq, mv, end), w in zip(plain, walks)
            ]
        missing = {}
        trails = []
        for w in walks:
            states, actions, end = w[:3]
            context = w[3] if len(w) > 3 else (27, 27)
            trail = []
            for st, action in zip([*states, end], [*actions, None]):
                key = (st.tobytes(), tuple(context))
                trail.append(key)
                if key not in self.cache:
                    missing.setdefault(key, (st, context))
                if action is not None:
                    context = (context[-1], action)
            trails.append((actions, trail, w[4] if len(w) > 4 else None))
        keys = list(missing)
        for i in range(0, len(keys), 128):
            batch = keys[i : i + 128]
            states, contexts = zip(*(missing[k] for k in batch))
            logits, stage, rem = self.predict(
                np.stack(states), np.array(contexts), self.model
            )
            costs = np.logaddexp.reduce(logits, axis=1)[:, None] - logits
            stagecost = np.logaddexp.reduce(stage, axis=1)[:, None] - stage
            for k, c, d, st in zip(batch, costs, rem.reshape(-1), stagecost):
                self.cache[k] = (c, float(d), st)
        return [
            (
                sum(float(self.cache[k][0][act]) for k, act in zip(tr, actions)),
                self.cache[tr[-1]][1],
                sum(float(self.cache[k][2][stage]) for k in tr[:-1])
                if stage is not None
                else 0.0,
            )
            for actions, tr, stage in trails
        ]


class MarkovScore:
    """Smoothed public training-fold trigram probabilities, with no state or stage features."""

    history = True

    def __init__(self, checkpoint):
        import torch

        logit = torch.load(checkpoint, map_location="cpu", weights_only=True)[
            "state_dict"
        ]["prior"].numpy()
        self.cost = np.logaddexp.reduce(logit, axis=-1)[:, :, None] - logit
        self.cache = {}

    def add(self, states):
        pass

    def assess(self, walks):
        output = []
        for w in walks:
            a, b = w[3] if len(w) > 3 else (27, 27)
            loss = 0.0
            for c in w[1]:
                loss += float(self.cost[a, b, c])
                a, b = b, c
            output.append((loss, 0.0, 0.0))
        return output


def walk(start, moves):
    states = []
    state = start
    for m in moves:
        states.append(state)
        state = state[MOVES[m]]
    return states, moves, state


def viewed(w, cross, include_hold=False):
    states, moves, end = w
    q, _ = ALIGN[cross]
    inputs = [s[q] for s in states]
    actions = list(relative(moves, cross))
    hold = HOLDS[cross]
    if include_hold and hold and states:
        inputs.insert(0, states[0])
        actions.insert(
            0, 18 + ["x", "y", "z"].index(hold[0]) * 3 + ["", "2", "'"].index(hold[1:])
        )
    return inputs, actions, end[q]


def build_stage(kind, before, after, cross, moves):
    old = facts(before, cross)
    new = facts(after, cross)
    if kind == "cross":
        if not new[0]:
            return None
        title = cross + " cross"
    elif kind == "pair":
        added = [i for i, (a, b) in enumerate(zip(old[1], new[1])) if not a and b]
        if not new[0] or not added or any(a and not b for a, b in zip(old[1], new[1])):
            return None
        title = (
            "Insert "
            + ", ".join(pairname(i, cross) for i in added)
            + " pair"
            + ("s" if len(added) > 1 else "")
        )
    elif kind == "oll":
        if not (new[0] and all(new[1]) and new[2]):
            return None
        title = ollcase(before, cross)
    else:
        if not new[3]:
            return None
        title = pllcase(before, cross)
    return {
        "kind": kind,
        "name": title,
        "moves": list(moves),
        "notation": display(relative(moves, cross)),
    }


def compile_plan(branch, start):
    steps = []
    cross = branch.cross
    state = start.copy()
    if HOLDS[cross]:
        steps.append(
            {
                "kind": "rotation",
                "name": "Hold " + cross + " on the bottom",
                "moves": [],
                "notation": HOLDS[cross],
            }
        )
    for st in branch.stages:
        after = apply(state, st["moves"])
        rebuilt = build_stage(st["kind"], state, after, cross, st["moves"])
        assert rebuilt == st
        assert np.array_equal(
            apply(align(state, cross), relative(st["moves"], cross)),
            align(after, cross),
        )
        if st["moves"]:
            steps.append(st)
        state = after
    assert np.array_equal(state, GOAL) and len(steps) <= 10
    return steps


def skipped(kind, b):
    c, p, o, done = facts(b.state, b.cross)
    return (
        done
        or (kind == "cross" and c)
        or (kind == "pair" and all(p))
        or (kind == "oll" and o and all(p) and c)
    )


def score(b, beta, weight, stage_weight):
    return (
        len(b.moves)
        + weight * b.remaining
        + beta * (b.nll + stage_weight * b.stage_nll)
    )


def search(
    scramble,
    oracle,
    policy,
    beta=1.0,
    weight=0.20,
    beam=3,
    rule=False,
    fixed_cross=None,
    variants=2,
    stage_weight=0.0,
    rank_branch=None,
    cross_lookahead=False,
):
    """Return a complete plan using the same branch ranking at each stage and at the goal."""
    if rank_branch is None:
        def rank_branch(branch):
            return score(branch, beta, weight, stage_weight)

    # The prefix of the scramble is passed to the public rule oracle to reconstruct the precise current state.
    start = apply(GOAL, scramble)
    crosses = [fixed_cross] if fixed_cross else list(FACES)
    history_length = getattr(policy, "history_length", 2)
    if rule and not fixed_cross:
        salt = hashlib.sha256(bytes(scramble)).digest()
        crosses = [FACES[int.from_bytes(salt[:4], "big") % 6]]
    branches = [Branch(c, start, (), []) for c in crosses]
    total = 0
    for kind in STAGES:
        needs = []
        out = []
        for b in branches:
            if skipped(kind, b):
                out.append(b)
            else:
                needs.append(b)
        qs = [
            dict(
                cross=b.cross,
                path=list(scramble) + list(b.moves),
                kind=kind,
                width=1 if rule else variants,
            )
            for b in needs
        ]
        macros = oracle.many(qs) if qs else []
        pending = []
        walks = []
        for b, choices in zip(needs, macros):
            for proposal in choices:
                moves = tuple(proposal["moves"])
                st, mv, end = walk(b.state, moves)
                description = build_stage(kind, b.state, end, b.cross, moves)
                if description is None:
                    continue
                pending.append((b, moves, end, description))
                previous = [27] * history_length
                if b.stages and HOLDS[b.cross]:
                    token = HOLDS[b.cross]
                    previous.append(
                        18 + 3 * "xyz".index(token[0]) + ["", "2", "'"].index(token[1:])
                    )
                previous.extend(relative(b.moves[-history_length:], b.cross))
                k = (
                    0
                    if kind == "cross"
                    else 5
                    if kind == "oll"
                    else 6
                    if kind == "pll"
                    else min(4, 1 + sum(facts(b.state, b.cross)[1]))
                )
                walks.append(
                    (
                        *viewed((st, mv, end), b.cross, not b.stages),
                        tuple(previous[-history_length:]),
                        k,
                    )
                )
                if rule:
                    break
        total += len(walks)
        values = (
            policy.assess(walks)
            if (not rule and policy is not None)
            else [(0.0, 0.0, 0.0)] * len(walks)
        )
        for (b, m, end, step), (nll, d, snll) in zip(pending, values):
            out.append(
                Branch(
                    b.cross,
                    end,
                    b.moves + m,
                    b.stages + [step],
                    b.nll + nll,
                    0.0 if np.array_equal(end, GOAL) else d,
                    b.stage_nll + snll,
                )
            )
        unique = {}
        for b in sorted(out, key=rank_branch):
            unique.setdefault((b.cross, b.state.tobytes()), b)
        if cross_lookahead and kind == "cross" and not rule:
            # First-pair opportunities only become visible after the cross.
            # Keep the highest-ranked path per color until one more stage is scored.
            best_color = {}
            for branch in unique.values():
                best_color.setdefault(branch.cross, branch)
            branches = list(best_color.values())
        else:
            branches = list(unique.values())[: 1 if rule else beam]
        if not branches:
            raise ValueError("No valid macro for stage " + kind)
    complete = [b for b in branches if np.array_equal(b.state, GOAL)]
    if not complete:
        raise ValueError("No complete solution")
    best = min(complete, key=rank_branch)
    instructions = compile_plan(best, start)
    return dict(
        cross=best.cross,
        moves=list(best.moves),
        notation=display(best.moves),
        instructions=instructions,
        verified=True,
        staged=True,
        score=rank_branch(best),
        candidate_count=total,
        stage_steps=sum(x["kind"] != "rotation" for x in instructions),
        rotations=int(bool(HOLDS[best.cross])),
        regrips=None,
        nll=best.nll,
        stage_nll=best.stage_nll,
        stage_weight=stage_weight,
    )
