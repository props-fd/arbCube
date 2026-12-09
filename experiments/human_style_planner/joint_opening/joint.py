"""Estimate a joint distribution of first physical turn and cross color for an unseen cuber."""

import argparse
from collections import defaultdict
import gzip
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from opening_experiment.opening import (
    apply,
    GOAL,
    FACES,
    canonical,
    display,
    parse,
    CrossOracle,
    pool_for_start,
    cg,
    distance_tables,
    GOALS,
    TRANSITIONS,
    new_key,
    open_history_policy,
)
from human_agreement.evaluate import human_cross
from boosted_policy import BoostedPolicy

ARMS = ("distance", "trees", "rewired", "graph")
SEED = 224158


def load_rows(path):
    with gzip.open(path, "rt") if path.suffix == ".gz" else path.open() as f:
        return [json.loads(s) for s in f]


def groups():
    data = defaultdict(list)
    for r in load_rows(ROOT / "data/human_trajectories.jsonl.gz"):
        if r["split"] not in ("train", "validation", "test") or any(
            m >= 18 for m in r["scramble_moves"]
        ):
            continue
        state = apply(GOAL, r["scramble_moves"])
        color = human_cross(r, state)
        data[r["split"]].append(
            {
                "id": r["id"],
                "athlete": r["athlete"],
                "scramble_moves": r["scramble_moves"],
                "key": cg.statekey(state).hex(),
                "first": canonical(r["actions"])[0],
                "color": -1 if color is None else FACES.index(color),
            }
        )
    for a, b in [("train", "validation"), ("train", "test"), ("validation", "test")]:
        for key in ["athlete", "key"]:
            assert set(r[key] for r in data[a]).isdisjoint(r[key] for r in data[b])
    return data


def geometry(scrambles):
    nxt, dist = distance_tables()
    face = np.arange(6)[:, None]
    turn = np.arange(18)[None, :]
    features = []
    for moves in scrambles:
        digits = GOALS.copy()
        for m in moves:
            digits = TRANSITIONS[m, digits]
        key = new_key(digits)
        before = dist[np.arange(6), key].astype(float)[:, None]
        after = dist[face, nxt[key]].astype(float)
        gain = before - after
        # Indicators share coefficients across positions and retain the observed color frame.
        feat = [
            np.broadcast_to(a, (6, 18))
            for a in [
                *(face == i for i in range(6)),
                *(turn == i for i in range(18)),
                gain,
                gain > 0,
                gain == 0,
                before,
                before == before.min(),
                after,
                (gain > 0) * (8 - before),
                (face == turn // 3),
                ((face + 3) % 6 == turn // 3),
                np.sum(gain > 0, axis=0),
                np.min(after, axis=0),
            ]
        ]
        # White and yellow crosses are disproportionately common. Every color gets the same interaction set.
        for c in range(6):
            feat.extend(
                [
                    (face == c) * gain,
                    np.broadcast_to((face == c) * before, (6, 18)),
                    (face == c) * (gain > 0),
                ]
            )
        features.append(np.stack(feat, axis=-1))
    return np.asarray(features, dtype=np.float32)


def predictor(arm):
    if arm == "trees":
        return BoostedPolicy(ROOT / "model/checkpoints", sys.executable, "cubie")
    if arm in ("graph", "rewired"):
        code = "graph" if arm == "graph" else "rewired"
        return open_history_policy(
            ROOT / "model/checkpoints" / f"cubie_{code}_ensemble.pt"
        ).eval()
    return None


@torch.inference_mode()
def move_prob(net, states, hist):
    if isinstance(net, BoostedPolicy):
        return np.exp(net.predict(states, hist)[0])
    return net(torch.as_tensor(states), torch.as_tensor(hist))[0].softmax(1).numpy()


@torch.inference_mode()
def grip_features(net, states):
    """Combine original and single-rotation forecasts in the initial physical turn frame."""
    blocks = []
    for lo in range(0, len(states), 256):
        b = states[lo : lo + 256]
        n = len(b)
        hist = np.full((n, 2), 27, dtype=np.int64)
        first = move_prob(net, b, hist)
        roles = np.zeros(
            (n, 6, 6, 18), dtype=np.float32
        )  # cross color, its location in held view, physical turn
        for rotation in [None, *range(18, 27)]:
            colors = (
                np.arange(6) if rotation is None else cg.GOAL[cg.PERMS[rotation]][4::9]
            )
            perm = 3 * colors[np.arange(18) // 3] + np.arange(18) % 3
            if rotation is None:
                probability = first[:, :18]
            else:
                hist[:, 1] = rotation
                probability = (
                    first[:, rotation, None]
                    * move_prob(net, b[:, cg.PERMS[rotation]], hist)[:, :18]
                )
                assert all(canonical([rotation, m]) == [perm[m]] for m in range(18))
            p = probability[:, np.argsort(perm)]
            for pos, color in enumerate(colors):
                roles[:, color, pos, :] += p
        # Relative mass on a role describes what grip the move policy favors for this turn.
        marginal = roles.sum(2).clip(1e-10)
        normalizer = marginal[:, 0, :].sum(1)[:, None, None]
        dist = (marginal / normalizer).clip(1e-9)
        rel = roles / marginal[:, :, None, :]
        feat = [np.log(dist), *(np.log(rel[:, :, i, :].clip(0.001)) for i in range(6))]
        blocks.append(np.stack(feat, axis=-1))
    return np.concatenate(blocks)


def standardized(x, scale=None):
    if scale is None:
        scale = x.reshape(-1, x.shape[-1]).std(0).clip(0.02)
    return torch.from_numpy(x / scale), scale


def likelihood(scores, rows):
    i = torch.arange(len(rows))
    c = torch.tensor([r["color"] for r in rows])
    m = torch.tensor([r["first"] for r in rows])
    both = c >= 0
    log = scores.flatten(1).log_softmax(1).reshape_as(scores)
    single = log.logsumexp(1)[i, m]
    joint = log[i, c.clip(min=0), m]
    return -torch.where(both, joint, single), -joint[both]


def fit(x, train, val):
    trainx, scale = standardized(x[: len(train)])
    valx, _ = standardized(x[len(train) :], scale)
    curve = []
    best = float("inf")
    for penalty in (0.0003, 0.003, 0.03):
        w = torch.zeros(x.shape[-1], requires_grad=True)
        opt = torch.optim.LBFGS([w], max_iter=70, line_search_fn="strong_wolfe")

        def loss():
            opt.zero_grad()
            value = (
                likelihood(trainx @ w, train)[0].mean()
                + 0.5 * penalty * w.square().sum()
            )
            value.backward()
            return value

        opt.step(loss)
        with torch.no_grad():
            nll = float(likelihood(valx @ w, val)[1].mean())
            curve.append([penalty, nll])
            if nll < best:
                best = nll
                retained = (w.detach().numpy() / scale).tolist()
                chosen = penalty
    return {
        "weights": retained,
        "penalty": chosen,
        "validation_joint_nll": best,
        "grid": curve,
    }


def stats(values, clusters, weights):
    v = np.asarray(values)
    valid = np.isfinite(v)
    total = weights @ np.bincount(
        clusters[valid], weights=v[valid], minlength=weights.shape[1]
    )
    n = weights @ np.bincount(clusters[valid], minlength=weights.shape[1])
    valid_draw = n > 0
    return [
        float(v[valid].mean()),
        *np.quantile(total[valid_draw] / n[valid_draw], [0.025, 0.975]).tolist(),
    ]


def compare(vectors, units):
    ids, ix = np.unique(units, return_inverse=True)
    w = np.random.default_rng(SEED).multinomial(
        len(ids), np.ones(len(ids)) / len(ids), size=5000
    )
    return {
        "models": {
            arm: {name: stats(values, ix, w) for name, values in d.items()}
            for arm, d in vectors.items()
        },
        "graph_minus": {
            arm: {k: stats(vectors["graph"][k] - v, ix, w) for k, v in d.items()}
            for arm, d in vectors.items()
            if arm != "graph"
        },
    }


def action_metrics(scores, rows):
    s = torch.as_tensor(scores).flatten(1).log_softmax(1).numpy().reshape(-1, 6, 18)
    i = np.arange(len(s))
    color = np.array([r["color"] for r in rows])
    move = np.array([r["first"] for r in rows])
    known = color >= 0
    v = {}
    for label, logp, target in [
        ("joint", s.reshape(len(s), 108), color * 18 + move),
        ("first", np.logaddexp.reduce(s, axis=1), move),
        ("cross", np.logaddexp.reduce(s, axis=2), color),
    ]:
        mask = np.ones(len(s), bool) if label == "first" else known
        order = np.argsort(-logp, axis=1, kind="stable")
        for k in [1, 3]:
            v[label + f"_top{k}"] = np.where(
                mask, (order[:, :k] == target[:, None]).any(1), np.nan
            )
        v[label + "_nll"] = np.where(mask, -logp[i, target.clip(min=0)], np.nan)
    return v


def rank_plans(plans, scores, k=3):
    # One output per distinct observable color/turn pair, tie-broken by shorter full plan.
    ranked = sorted(
        (p for p in plans if p["opening"] is not None),
        key=lambda p: (
            -scores[FACES.index(p["cross"]), p["opening"]],
            len(p["moves"]),
            p["moves"],
            p["cross"],
        ),
    )
    selected = []
    seen = set()
    for p in ranked:
        case = (p["cross"], p["opening"])
        if case not in seen:
            seen.add(case)
            selected.append(p)
        if len(selected) == k:
            break
    return selected


def pool_eval(panel, labels, probs, out, tag, oracle):
    vectors = {a: defaultdict(list) for a in ARMS}
    ids = []
    data = []
    coverage = []
    n = 0
    gold = 0
    with (out / (tag + "_plans.jsonl")).open("w") as f:
        for i, start in enumerate(panel):
            plans = pool_for_start(start["scramble_moves"], oracle)
            n += len(plans)
            truths = [(r["color"], r["first"]) for r in labels[i] if r["color"] >= 0]
            if not truths:
                continue
            gold += len(truths)
            available = {(FACES.index(p["cross"]), p["opening"]) for p in plans}
            coverage.append(np.mean([t in available for t in truths]))
            ids.append(start["id"])
            rec = {
                "id": start["id"],
                "n_labels": len(truths),
                "joint_votes": truths,
                "n_candidates": len(plans),
                "methods": {},
            }
            for arm, all_s in probs.items():
                choices = rank_plans(plans, all_s[i])
                pairs = [(FACES.index(p["cross"]), p["opening"]) for p in choices]
                for k in [1, 3]:
                    subset = pairs[:k]
                    values = {
                        "joint": np.mean([t in subset for t in truths]),
                        "first": np.mean(
                            [m in {v[1] for v in subset} for _, m in truths]
                        ),
                        "cross": np.mean(
                            [c in {v[0] for v in subset} for c, _ in truths]
                        ),
                    }
                    for name, val in values.items():
                        vectors[arm][name + f"_top{k}"].append(val)
                rec["methods"][arm] = pairs
                for rank, plan in enumerate(choices, 1):
                    f.write(
                        json.dumps(
                            {"id": start["id"], "method": arm, "rank": rank, **plan},
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
            data.append(rec)
    (out / (tag + "_per_start.json")).write_text(json.dumps(data, indent=2) + "\n")
    v = {a: {k: np.asarray(n) for k, n in vals.items()} for a, vals in vectors.items()}
    return {
        "starts": len(ids),
        "labeled_references": gold,
        "all_offered_replayed_candidates": n,
        "candidate_joint_coverage": float(np.mean(coverage)),
        **compare(v, ids),
    }


def fitted_scores(arm, rows, geometric, params):
    if arm != "distance":
        net = predictor(arm)
        try:
            boards = np.stack([apply(GOAL, r["scramble_moves"]) for r in rows])
            extra = grip_features(net, boards)
            geometric = np.concatenate((geometric, extra), -1)
        finally:
            if hasattr(net, "close"):
                net.close()
    return geometric @ np.asarray(params["weights"], dtype=np.float32)


def train(out):
    human = groups()
    tr, val, te = (human[s] for s in ("train", "validation", "test"))
    print(
        "Source counts",
        [(s, len(v), sum(r["color"] >= 0 for r in v)) for s, v in human.items()],
        flush=True,
    )
    trainrows = tr + val
    g = geometry([r["scramble_moves"] for r in trainrows])
    boards = np.stack([apply(GOAL, r["scramble_moves"]) for r in trainrows])
    fits = {}
    for arm in ARMS:
        x = g
        net = predictor(arm)
        try:
            if net is not None:
                x = np.concatenate((g, grip_features(net, boards)), -1)
        finally:
            if hasattr(net, "close"):
                net.close()
        fits[arm] = fit(x, tr, val)
        print(arm, "validation", fits[arm]["validation_joint_nll"], flush=True)
    (out / "weights.json").write_text(json.dumps(fits, indent=2) + "\n")
    g = geometry([r["scramble_moves"] for r in te])
    logs = {a: fitted_scores(a, te, g, fits[a]) for a in ARMS}
    direct = compare(
        {a: action_metrics(v, te) for a, v in logs.items()}, [r["athlete"] for r in te]
    )
    print("Direct graph", direct["models"]["graph"], flush=True)
    panel = load_rows(ROOT / "human_agreement/starts.jsonl")
    refs = load_rows(ROOT / "human_agreement/references.jsonl")
    ids = {r["id"]: i for i, r in enumerate(te)}
    reference = defaultdict(list)
    for r in refs:
        i = ids[r["solve_id"]]
        assert (
            te[i]["color"] == (-1 if r["cross"] is None else FACES.index(r["cross"]))
            and te[i]["first"] == r["first_turn"]
        )
        reference[r["id"]].append(i)
    panel_labels = [[te[i] for i in reference[r["id"]]] for r in panel]
    panel_ix = [reference[r["id"]][0] for r in panel]
    excluded = {r["key"] for group in panel_labels for r in group}
    # One labeled recording per new rotation-class, chosen by a fixed hash of solve id; no inspection of metrics.
    extra_ix = []
    seen = set(excluded)
    for i in sorted(
        range(len(te)),
        key=lambda i: hashlib.sha256(
            ("opening-joint-224|" + te[i]["id"]).encode()
        ).digest(),
    ):
        if te[i]["color"] >= 0 and te[i]["key"] not in seen:
            extra_ix.append(i)
            seen.add(te[i]["key"])
        if len(extra_ix) == 240:
            break
    oracle = CrossOracle()
    try:
        first = pool_eval(
            panel,
            panel_labels,
            {a: v[panel_ix] for a, v in logs.items()},
            out,
            "panel",
            oracle,
        )
        print("42-start panel done", flush=True)
        expanded = pool_eval(
            [te[i] for i in extra_ix],
            [[te[i]] for i in extra_ix],
            {a: v[extra_ix] for a, v in logs.items()},
            out,
            "additional",
            oracle,
        )
    finally:
        oracle.close()
    result = {
        "counts": {
            s: {
                "solves": len(v),
                "joint_labels": sum(r["color"] >= 0 for r in v),
                "athletes": len({r["athlete"] for r in v}),
            }
            for s, v in human.items()
        },
        "direct": direct,
        "panel": first,
        "additional": expanded,
    }
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print("Completed", out / "summary.json", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--solve")
    p.add_argument("--method", choices=ARMS, default="graph")
    p.add_argument("--k", type=int, choices=(1, 3), default=3)
    p.add_argument("--json", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    if a.solve is None:
        a.out.mkdir(parents=True, exist_ok=True)
        train(a.out)
        return
    scramble = list(parse(a.solve))
    if np.array_equal(apply(GOAL, scramble), GOAL):
        print("[]" if a.json else "Already solved.")
        return
    fit = json.loads((a.out / "weights.json").read_text())[a.method]
    logits = fitted_scores(
        a.method, [{"scramble_moves": scramble}], geometry([scramble]), fit
    )[0]
    oracle = CrossOracle()
    try:
        plans = rank_plans(pool_for_start(scramble, oracle), logits, k=a.k)
    finally:
        oracle.close()
    if a.json:
        print(json.dumps(plans))
        return
    for i, plan in enumerate(plans, 1):
        print(
            f"Plan {i}. {plan['cross']} cross, {len(plan['moves'])} turns. Start white up and green front."
        )
        for step in plan["instructions"]:
            print(f"  {step['name']}  {step['notation']}")
        print("  Original-frame moves ", display(plan["moves"]))


if __name__ == "__main__":
    main()
