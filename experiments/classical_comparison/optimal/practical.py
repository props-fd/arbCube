"""Compare practical, native contact and learned orderings in optimal IDA*."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from run import bootstrap, shortest_verified
from pairs import JointPatterns
from solver import OrientedPieces, backward_table, solve
from native import CubieMessages

HERE = Path(__file__).resolve().parent


def main(root):
    sys.path.insert(0, str(root / "experiments/dimension_transfer/solutions"))
    from puzzle import color_string, encode_move, load_engine, replay, sample

    torch.set_num_threads(1)
    cube = load_engine(root / "cubetransfer.zip")("3333")
    sys.path.insert(0, str(HERE.parent / "bonds"))
    from evaluate import Scorer
    from fast import FastFrame
    from pose import FrameGraph

    frame = FrameGraph(cube)
    fast = FastFrame(frame)
    pdb = OrientedPieces(cube)
    joint = JointPatterns(pdb)
    tail = backward_table(cube, 3)
    native = CubieMessages(cube, pdb)
    labels = ["4d_graph", "3d_graph", "4d_node"]
    nets = {name: Scorer(frame, name).model for name in labels}
    hand = ["bonds", "frame", "coherence", "local"]
    guides = {}
    for name, net in nets.items():

        @torch.inference_mode()
        def predict(s, model=net):
            return model(torch.from_numpy(fast.describe(s[None])))[0].numpy()

        guides[name] = predict

    def handmade(s, mode):
        f = fast.describe(s[None], False)[0]
        if mode == "bonds":
            return f.sum(-1) * 4
        if mode == "coherence":
            return f[:, 3:].sum(-1) * 4
        if mode == "local":
            return f[:, :3].sum(-1) * 4
        return f[:, 0] * 4

    guides.update({m: (lambda s, m=m: handmade(s, m)) for m in hand})
    gids = set((HERE.parent / "bonds/results/fitting_ids_4d.txt").read_text().split())
    gids.update((HERE / "results/student_fit_hashes.txt").read_text().split())
    for p in (root / "experiments/graph_transfer/encoder/results").glob(
        "train_4d*.jsonl"
    ):
        gids.update(json.loads(l)["state_sha256"] for l in p.read_text().splitlines())
    blocked = set()
    files = [
        HERE / "results" / f
        for f in (
            "paths.jsonl",
            "confirmation_paths.jsonl",
            "pair_paths.jsonl",
            "contact_paths.jsonl",
        )
    ]
    files += list((HERE.parent / "bonds/results").glob("*paths.jsonl"))
    files += [root / "experiments/graph_transfer/cases.jsonl"]
    for p in files:
        blocked.update(json.loads(l)["start"] for l in p.read_text().splitlines())

    def cohort(seed, n):
        out = []
        for d in (6, 7):
            accepted = 0
            for s, ids in sample(cube, d, n + 96, seed):
                s = s.astype(np.uint8)
                h = hashlib.sha256(s.tobytes()).hexdigest()
                txt = color_string(s)
                if h in gids or txt in blocked:
                    continue
                blocked.add(txt)
                out.append((s, ids, d))
                accepted += 1
                if accepted == n:
                    break
            assert accepted == n
        return out

    val = cohort(27415089, 32)
    test = cohort(62180521, 128)
    # Regression check: the network sees identical histograms from either implementation.
    # The hand scores use direct group totals, with equivalent floating-point formulas.
    probe = np.stack([s for s, _, _ in val[:12]])
    np.testing.assert_allclose(
        frame.signatures(probe), fast.describe(probe), rtol=0, atol=0
    )
    from pose import hand_scores

    tie_counts = {}
    for name in hand:
        old = hand_scores(frame.signatures(probe))[name] * 4
        new = np.stack([guides[name](s) for s in probe])
        np.testing.assert_allclose(old, new, rtol=0, atol=2e-5)
        # Numerical reorderings of otherwise tied heuristic values are allowed.
        old_diff = old[:, :, None] - old[:, None, :]
        new_diff = new[:, :, None] - new[:, None, :]
        assert not np.any((np.abs(old_diff) > 1.0e-5) & (old_diff * new_diff <= 0))
        tie_counts[name] = int(
            np.count_nonzero((np.sign(old_diff) != np.sign(new_diff)))
        )
    learnt = dict(np.load(HERE / "results/students.npz"))
    selected = {}
    stats = []

    def config(label, scheme, blend, pair):
        # A callable and exact IDA* options for the frozen scoring rule.
        if label in guides:
            return (guides[label], ("square", 1.0, "all"), None)
        weights = learnt.get(label)
        return (None, ("square", 0, "all"), native.ordering(scheme, weights, blend))

    def solve_one(s, cfg, pair):
        guide, params, scorer = cfg
        return solve(
            cube,
            pdb,
            tail,
            guide,
            s,
            params,
            8,
            3,
            True,
            joint if pair else None,
            scorer,
        )

    for pair in (True, False):
        candidate_schemes = ["single", "pair", "both"] if pair else ["single"]
        classical_specs = [("pdb", s, 0) for s in candidate_schemes]
        if pair:
            classical_specs += [(h, "both", 0) for h in hand]

        def select(tag, specs):
            options = []
            for name, scheme, weight in specs:
                cfg = config(name, scheme, weight, pair)
                obs = [solve_one(s, cfg, pair) for s, _, _ in val]
                rec = dict(
                    task=tag,
                    pair=pair,
                    label=name,
                    scheme=scheme,
                    weight=weight,
                    nodes=sum(v["expanded"] for v in obs),
                    seconds=sum(v["seconds"] for v in obs),
                )
                stats.append(rec)
                options.append(rec)
            best = min(options, key=lambda v: (v["nodes"], v["seconds"]))
            selected[tag] = best
            print("selected", best, flush=True)
            return best

        suffix = "pair" if pair else "single"
        select("symbolic_" + suffix, classical_specs)
        pdb_only = min(
            (s for s in stats if s["label"] == "pdb" and s["pair"] == pair),
            key=lambda v: v["nodes"],
        )
        selected["pdb_" + suffix] = pdb_only
        for name in learnt.keys():
            select(
                name + "_" + suffix,
                [(name, pdb_only["scheme"], f) for f in (0.35, 0.65, 1.0)],
            )
    for name in labels:
        selected[name] = dict(label=name, scheme="both", weight=1.0, pair=True)
    (HERE / "results/practical_selection.json").write_text(
        json.dumps(
            dict(fitting=stats, chosen=selected, tie_sign_changes=tie_counts), indent=2
        )
        + "\n"
    )
    rows = []
    cached = {
        tag: config(v["label"], v["scheme"], v["weight"], v["pair"])
        for tag, v in selected.items()
    }
    with (HERE / "results/practical_paths.jsonl").open("w") as out:
        for case, (s, ids, d) in enumerate(test):
            row = dict(
                case=case + 1,
                walk_length=d,
                start=color_string(s),
                scramble=" ".join(encode_move(cube.moves[a]) for a in ids),
            )
            tags = list(selected)
            offset = case % len(tags)
            order = tags[offset:] + tags[:offset]
            # All methods alternate against differing neighbors, warm caches shared.
            for rep in range(3):
                if rep == 2:
                    order = order[4:] + order[:4]
                for tag in order if rep != 1 else order[::-1]:
                    v = solve_one(s, cached[tag], selected[tag]["pair"])
                    moves = v.pop("ids")
                    if rep == 0:
                        assert cube.is_solved(replay(cube, s, moves))
                        row[tag] = dict(
                            **v,
                            length=len(moves),
                            solution=" ".join(
                                encode_move(cube.moves[a]) for a in moves
                            ),
                            times=[v["seconds"]],
                        )
                    else:
                        assert v["expanded"] == row[tag]["expanded"]
                        row[tag]["times"].append(v["seconds"])
            lengths = {row[tag]["length"] for tag in selected}
            assert len(lengths) == 1 and shortest_verified(cube, tail, s, lengths.pop())
            for tag in selected:
                row[tag]["seconds"] = float(np.median(row[tag]["times"]))
            rows.append(row)
            print(json.dumps(row), file=out, flush=True)
            if (case + 1) % 32 == 0:
                print("eval", case + 1, flush=True)
    methods = {
        tag: {
            k: float(np.mean([r[tag][k] for r in rows]))
            for k in ("seconds", "expanded")
        }
        for tag in selected
    }
    results = {}
    for tag in selected:
        suffix = "pair" if selected[tag]["pair"] else "single"
        for ref in {"pdb_" + suffix, "symbolic_" + suffix}:
            if tag == ref:
                continue
            paired = [
                dict(walk_length=r["walk_length"], classical=r[ref], graph=r[tag])
                for r in rows
            ]
            results[f"{tag}_vs_{ref}"] = bootstrap(paired, np.random.default_rng(56213))
    (HERE / "results/practical_summary.json").write_text(
        json.dumps(
            dict(
                means=methods,
                contrasts=results,
                distances=dict(Counter(r["4d_graph"]["length"] for r in rows)),
            ),
            indent=2,
        )
        + "\n"
    )
    print("summary", methods, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    main(p.parse_args().root.resolve())
