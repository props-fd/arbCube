"""Rank legal CFOP openings using exact cross distances and a graph policy trained on human moves."""

import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import sys
import numpy as np
import torch

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
parser.add_argument(
    "--solve",
    metavar="SCRAMBLE",
    help="Return a verified full plan for this face-turn scramble.",
)
parser.add_argument(
    "--method",
    choices=("physical_graph", "rewired_graph", "exact_distance"),
    default="physical_graph",
)
parser.add_argument(
    "--weights",
    type=Path,
    help="Saved validation_selection.json (default: adjacent to this script).",
)
parser.add_argument(
    "--json",
    action="store_true",
    help="Print the complete plan, including fixed-frame and displayed turns.",
)
args = parser.parse_args() if __name__ == "__main__" else parser.parse_args([])
root, out = args.root.resolve(), args.out.resolve()
if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [
    str(root / name) for name in ("assessment", "model", "cross_search", "solver")
] + [str(root)]
from human_judge import canonical
from trajectory import BOARD, rollout
from data import cube_graph as cg
from cross_paths import CrossOracle, GOALS, TRANSITIONS, distance_tables, new_key
from cube import FACES, GOAL, display, parse, apply
from planner import Branch, build_stage, compile_plan, skipped, STAGES
from history_policy import open_history_policy
from verify_outputs import inspect


def read_lines(path):
    with path.open() as rows:
        return list(map(json.loads, rows))


def records():
    with gzip.open(root / "data/human_trajectories.jsonl.gz", "rt") as rows:
        return list(map(json.loads, rows))


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def dist_features(scrambles):
    nxt, distances = distance_tables()
    features = []
    for moves in scrambles:
        digits = GOALS.copy()
        for turn in moves:
            digits = TRANSITIONS[turn, digits]
        keys = new_key(digits)
        before = distances[np.arange(6), keys].astype(float)
        after = distances[np.arange(6)[:, None], nxt[keys]].T.astype(float)
        gain = before - after
        # Learn face-specific preferences from human training starts. A white cross is often selected.
        # Candidate-specific indicators allow different turn frequencies in the home grip.
        features.append(
            np.column_stack(
                [
                    np.eye(18),
                    after,
                    gain,
                    gain > 0,
                    gain == 0,
                    (gain > 0) * (8.0 - before),
                    after.min(1),
                    gain.max(1),
                ]
            )
        )
    return np.stack(features).astype("float32")


@torch.inference_mode()
def graph_opening(model, states):
    """Marginalize over zero or one initial grip rotation, then condition on a face turn."""
    components = []
    for index in range(0, len(states), 128):
        batch = states[index : index + 128]
        history = torch.full((len(batch), 2), 27, dtype=torch.long)
        first = model(torch.as_tensor(batch), history)[0].softmax(1).numpy()
        result = first[:, :18].copy()
        for rotation in range(18, 27):
            rotated = batch[:, cg.PERMS[rotation]]
            history[:, 1] = rotation
            following = (
                model(torch.as_tensor(rotated), history)[0].softmax(1).numpy()[:, :18]
            )
            physical = (
                3 * cg.GOAL[cg.PERMS[rotation]][4::9][np.arange(18) // 3]
                + np.arange(18) % 3
            )
            assert all(canonical([rotation, m]) == [physical[m]] for m in range(18))
            result[:, physical] += first[:, rotation, None] * following
        components.append(result / result.sum(1, keepdims=True))
    return np.concatenate(components)


def fit(x, y, vx, vy):
    mean = x.mean((0, 1))
    scale = x.std((0, 1)).clip(0.01)
    xt = torch.tensor((x - mean) / scale)
    yt = torch.tensor(y)
    vt = torch.tensor((vx - mean) / scale)
    vyt = torch.tensor(vy)
    choices = []
    for penalty in (0.0003, 0.003, 0.03):
        w = torch.zeros(x.shape[-1], requires_grad=True)
        optimizer = torch.optim.LBFGS(
            [w], lr=1.0, max_iter=80, line_search_fn="strong_wolfe"
        )

        def closure():
            optimizer.zero_grad()
            ce = torch.nn.functional.cross_entropy(xt @ w, yt)
            loss = ce + penalty * w.square().sum() / 2
            loss.backward()
            return loss

        optimizer.step(closure)
        with torch.no_grad():
            choices.append(
                (
                    float(torch.nn.functional.cross_entropy(vt @ w, vyt)),
                    penalty,
                    w.detach().numpy().copy(),
                )
            )
    best = min(choices, key=lambda r: r[0])
    weights = best[2]
    return (weights / scale).copy(), {
        "regularization": best[1],
        "validation_nll": best[0],
        "grid": [{"regularization": r[1], "validation_nll": r[0]} for r in choices],
        "raw_coefficients": (weights / scale).tolist(),
    }


def features(labels, rows, nets):
    scrambles = [r["scramble_moves"] for r in rows]
    x = dist_features(scrambles)
    states = np.stack([apply(GOAL, s) for s in scrambles])
    result = {"exact_distance": x}
    for name, net in nets.items():
        p = graph_opening(net, states)
        result[name] = np.concatenate(
            (x, np.log(np.maximum(p, 1e-10))[:, :, None]), axis=2
        )
    y = np.array([canonical(r["actions"])[0] for r in rows]) if labels else None
    return result, y


def pool_for_start(scramble, oracle):
    """Retain one short cross path for every offered color/first-turn pair before completing it."""
    initial = apply(GOAL, scramble)
    branches = []
    requests = [dict(cross=c, path=scramble, kind="cross", width=2) for c in FACES]
    for cross, offers in zip(FACES, oracle.many(requests)):
        by_turn = {}
        for proposal in offers:
            path = tuple(proposal["moves"])
            endpoint = apply(initial, path)
            stage = build_stage("cross", initial, endpoint, cross, path)
            if stage is not None:
                key = path[0] if path else None
                if key not in by_turn or (len(path), path) < (
                    len(by_turn[key].moves),
                    by_turn[key].moves,
                ):
                    by_turn[key] = Branch(cross, endpoint, path, [stage])
        branches.extend(by_turn.values())
    for kind in STAGES[1:]:
        todo = [i for i, branch in enumerate(branches) if not skipped(kind, branch)]
        qs = [
            dict(
                cross=branches[i].cross,
                path=scramble + list(branches[i].moves),
                kind=kind,
                width=2,
            )
            for i in todo
        ]
        for i, offers in zip(todo, oracle.many(qs) if qs else []):
            b = branches[i]
            for path in sorted(
                {tuple(opt["moves"]) for opt in offers}, key=lambda seq: (len(seq), seq)
            ):
                end = apply(b.state, path)
                stage = build_stage(kind, b.state, end, b.cross, path)
                if stage is not None:
                    branches[i] = Branch(
                        b.cross, end, b.moves + path, b.stages + [stage]
                    )
                    break
            else:
                raise ValueError(f"No legal continuation for {kind}")
    plans = []
    for b in branches:
        plan = dict(
            scramble_moves=scramble,
            cross=b.cross,
            moves=list(b.moves),
            instructions=compile_plan(b, initial),
            staged=True,
            verified=True,
        )
        assert inspect(plan) and np.array_equal(
            rollout(scramble, b.moves)[-1], BOARD.goal_color
        )
        plan["opening"] = canonical(b.moves)[0]
        plans.append(plan)
    return sorted(plans, key=lambda r: (len(r["moves"]), r["moves"], r["cross"]))


def boot(values, weights):
    arr = np.array(values, dtype=float)
    return [
        float(arr.mean()),
        *np.quantile(weights @ arr / len(arr), [0.025, 0.975]).tolist(),
    ]


def main():
    torch.set_num_threads(1)
    torch.manual_seed(712)
    humans = records()
    panel = read_lines(root / "human_agreement/starts.jsonl")

    def start_key(moves):
        state = cg.apply(GOAL, moves)
        relative = state[4::9].argsort()[state].astype("uint8")
        return cg.statekey(relative)

    keys = {r["id"]: start_key(r["scramble_moves"]) for r in humans}
    panel_keys = {cg.statekey(apply(GOAL, r["scramble_moves"])) for r in panel}
    original = {
        s: [r for r in humans if r["split"] == s]
        for s in ("train", "validation", "test")
    }
    original_training_keys = {keys[r["id"]] for r in original["train"]}
    train = [
        r
        for r in original["train"]
        if all(m < 18 for m in r["scramble_moves"]) and keys[r["id"]] not in panel_keys
    ]
    val = [
        r
        for r in original["validation"]
        if all(m < 18 for m in r["scramble_moves"])
        and keys[r["id"]] not in panel_keys | original_training_keys
    ]
    val_keys = {keys[r["id"]] for r in val}
    assert {r["athlete"] for r in train}.isdisjoint(
        {r["athlete"] for r in val + original["test"]}
    )
    assert {r["athlete"] for r in val}.isdisjoint(
        {r["athlete"] for r in original["test"]}
    )
    nets = {
        arm: open_history_policy(
            root / ("model/checkpoints/cubie_" + source + "_ensemble.pt")
        ).eval()
        for arm, source in [("physical_graph", "graph"), ("rewired_graph", "rewired")]
    }
    print("Extracting opening features:", len(train), len(val), flush=True)
    tx, ty = features(True, train, nets)
    vx, vy = features(True, val, nets)
    weights, selection = {}, {}
    for method in tx:
        weights[method], selection[method] = fit(tx[method], ty, vx[method], vy)
    dump(out / "validation_selection.json", selection)
    # Test-reference votes are first loaded only after all choices and weights are frozen.
    refs = defaultdict(list)
    for row in read_lines(root / "human_agreement/references.jsonl"):
        refs[row["id"]].append(row)
    px, _ = features(False, panel, nets)
    test = [
        r
        for r in original["test"]
        if all(m < 18 for m in r["scramble_moves"])
        and keys[r["id"]] not in original_training_keys | val_keys
    ]
    xx, y = features(True, test, nets)
    direct = {}
    direct_rows = {}
    likelihood = {}
    athletes = np.array([r["athlete"] for r in test])
    names, idx = np.unique(athletes, return_inverse=True)
    draw = np.random.default_rng(12240).multinomial(
        len(names), np.full(len(names), 1 / len(names)), 10000
    )
    denom = draw @ np.bincount(idx)

    def athlete_stats(v):
        sums = np.bincount(idx, weights=v)
        return [
            float(v.mean()),
            *np.quantile((draw @ sums) / denom, [0.025, 0.975]).tolist(),
        ]

    for method in tx:
        logits = torch.tensor(xx[method] @ weights[method])
        logp = logits.log_softmax(1).numpy()
        correct = (logp.argmax(1) == y).astype(float)
        direct_rows[method] = correct
        likelihood[method] = -logp[np.arange(len(y)), y]
        direct[method] = {
            "accuracy_athlete_ci": athlete_stats(correct),
            "move_nll": float(-logp[np.arange(len(y)), y].mean()),
        }
    direct["paired_graph_minus_classical"] = athlete_stats(
        direct_rows["physical_graph"] - direct_rows["exact_distance"]
    )
    direct["paired_graph_minus_rewired"] = athlete_stats(
        direct_rows["physical_graph"] - direct_rows["rewired_graph"]
    )
    direct["paired_graph_minus_classical_nll"] = athlete_stats(
        likelihood["physical_graph"] - likelihood["exact_distance"]
    )
    direct["paired_graph_minus_rewired_nll"] = athlete_stats(
        likelihood["physical_graph"] - likelihood["rewired_graph"]
    )
    print(
        "Generating shared verified complete solutions for",
        len(panel),
        "starts",
        flush=True,
    )
    oracle = CrossOracle()
    per_start = []
    sol_count = 0
    try:
        with (out / "selected_plans.jsonl").open("w") as fout:
            for i, start in enumerate(panel):
                plans = pool_for_start(start["scramble_moves"], oracle)
                methods = {}
                votes = Counter(r["first_turn"] for r in refs[start["id"]])
                n = sum(votes.values())
                offered = set(p["opening"] for p in plans)
                sol_count += len(plans)
                for label, x in px.items():
                    logits = x[i] @ weights[label]
                    selected = max(plans, key=lambda p: logits[p["opening"]])
                    methods[label] = {
                        "opening": selected["opening"],
                        "turns": len(selected["moves"]),
                        "agreement": votes[selected["opening"]] / n,
                    }
                    fout.write(
                        json.dumps(dict(id=start["id"], method=label, **selected))
                        + "\n"
                    )
                per_start.append(
                    dict(
                        id=start["id"],
                        humans=n,
                        human_votes=dict(votes),
                        full_candidates=len(plans),
                        available_turns=sorted(offered),
                        in_original_pretraining_starts=cg.statekey(
                            apply(GOAL, start["scramble_moves"])
                        )
                        in original_training_keys,
                        candidate_coverage=sum(
                            v for a, v in votes.items() if a in offered
                        )
                        / n,
                        human_agreement=sum(v * (v - 1) for v in votes.values())
                        / (n * (n - 1)),
                        methods=methods,
                    )
                )
    finally:
        oracle.close()
    dump(out / "per_start.json", per_start)
    n = len(per_start)
    draw = np.random.default_rng(12241).multinomial(n, [1 / n] * n, 10000)
    agree = {m: np.array([r["methods"][m]["agreement"] for r in per_start]) for m in px}
    old_plans = {
        r["id"]: r for r in read_lines(root / "human_agreement/short_piece.jsonl")
    }
    assert set(old_plans) == {r["id"] for r in per_start}
    prior_agreement = []
    for record in per_start:
        plan = old_plans[record["id"]]
        assert inspect(plan)
        opening = canonical(plan["moves"])[0]
        prior_agreement.append(record["human_votes"].get(opening, 0) / record["humans"])
    summary = {
        "training_solves": len(train),
        "validation_solves": len(val),
        "direct_test_solves": len(test),
        "direct_test_athletes": len(names),
        "panel_starts_in_pretrained_policy_training_fold": sum(
            r["in_original_pretraining_starts"] for r in per_start
        ),
        "panel_starts": n,
        "panel_references": sum(r["humans"] for r in per_start),
        "complete_verified_candidates": sol_count,
        "candidate_coverage": boot([r["candidate_coverage"] for r in per_start], draw),
        "recorded_human_pair_agreement": boot(
            [r["human_agreement"] for r in per_start], draw
        ),
        "unrestricted_first_turn": direct,
        "complete_plan_first_turn": {m: boot(v, draw) for m, v in agree.items()},
        "mean_plan_turns": {
            m: np.mean([r["methods"][m]["turns"] for r in per_start]) for m in agree
        },
        "plan_graph_minus_classical": boot(
            agree["physical_graph"] - agree["exact_distance"], draw
        ),
        "prior_planner_first_turn": boot(prior_agreement, draw),
        "plan_graph_minus_prior_planner": boot(
            agree["physical_graph"] - prior_agreement, draw
        ),
        "plan_graph_minus_rewired": boot(
            agree["physical_graph"] - agree["rewired_graph"], draw
        ),
    }
    dump(out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


def solve(scramble_text):
    torch.set_num_threads(1)
    try:
        scramble = list(parse(scramble_text))
    except ValueError:
        parser.error("Use face turns U R F D L B with optional 2 or apostrophe.")
    state = apply(GOAL, scramble)
    if np.array_equal(state, GOAL):
        plan = dict(
            scramble_moves=scramble,
            cross="D",
            moves=[],
            instructions=[],
            staged=True,
            verified=True,
            opening=None,
        )
        assert inspect(plan)
    else:
        path = args.weights or Path(__file__).resolve().with_name(
            "validation_selection.json"
        )
        weights = np.array(
            json.loads(path.read_text())[args.method]["raw_coefficients"],
            dtype=np.float32,
        )
        nets = {}
        if args.method != "exact_distance":
            family = "graph" if args.method == "physical_graph" else "rewired"
            nets[args.method] = open_history_policy(
                root / "model/checkpoints" / f"cubie_{family}_ensemble.pt"
            ).eval()
        x, _ = features(False, [{"scramble_moves": scramble}], nets)
        logits = x[args.method][0] @ weights
        oracle = CrossOracle()
        try:
            plans = pool_for_start(scramble, oracle)
        finally:
            oracle.close()
        plan = max(plans, key=lambda p: logits[p["opening"]])
    if args.json:
        print(json.dumps(plan, indent=2))
    elif not plan["moves"]:
        print("The cube is already solved.")
    else:
        print("Start with white up and green front.")
        for number, instruction in enumerate(plan["instructions"], 1):
            print(f"{number}. {instruction['name']}: {instruction['notation']}")
        print(
            f"Full solution in the starting grip ({len(plan['moves'])} turns): {display(plan['moves'])}"
        )


if __name__ == "__main__":
    if args.solve is None:
        main()
    else:
        solve(args.solve)
