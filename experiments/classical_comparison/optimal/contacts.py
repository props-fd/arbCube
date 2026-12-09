"""Use the contact-based move graphs inside an exact PDB–IDA* solver."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from run import bootstrap, shortest_verified
from solver import OrientedPieces, backward_table, solve
from pairs import JointPatterns

HERE = Path(__file__).resolve().parent


def main(root):
    sys.path.insert(0, str(root / "experiments/dimension_transfer/solutions"))
    from puzzle import color_string, encode_move, load_engine, replay, sample

    torch.set_num_threads(1)
    cube = load_engine(root / "cubetransfer.zip")("3333")
    sys.path.insert(0, str(HERE.parent / "bonds"))
    from evaluate import Scorer
    from pose import FrameGraph

    graph = FrameGraph(cube)
    pdb = OrientedPieces(cube)
    pair = JointPatterns(pdb)
    table = backward_table(cube, 3)
    graph_names = ("4d_graph", "3d_graph", "4d_node", "bonds", "frame")
    scorers = {name: Scorer(graph, name) for name in graph_names}
    reused = set()
    for fn in ("paths.jsonl", "pair_paths.jsonl", "confirmation_paths.jsonl"):
        reused.update(
            json.loads(l)["start"]
            for l in (HERE / "results" / fn).read_text().splitlines()
        )
    for fn in ("val_paths.jsonl", "test_paths.jsonl", "confirmation_paths.jsonl"):
        for l in (HERE.parent / "bonds/results" / fn).read_text().splitlines():
            r = json.loads(l)
            if "start" in r:
                reused.add(r["start"])
            else:
                from puzzle import decode_move

                s = replay(
                    cube,
                    cube.solved,
                    [decode_move(t, cube) for t in r["scramble"].split()],
                )
                reused.add(color_string(s))
    reused.update(
        json.loads(l)["start"]
        for l in (root / "experiments/graph_transfer/cases.jsonl")
        .read_text()
        .splitlines()
    )
    skip = set((HERE.parent / "bonds/results/fitting_ids_4d.txt").read_text().split())
    for p in (root / "experiments/graph_transfer/encoder/results").glob(
        "train_4d*.jsonl"
    ):
        skip.update(json.loads(l)["state_sha256"] for l in p.read_text().splitlines())

    def cases(seed, n):
        result = []
        for d in (6, 7):
            c = 0
            for state, ids in sample(cube, d, n + 32, seed):
                state = state.astype(np.uint8)
                key = color_string(state)
                if key in reused or hashlib.sha256(state.tobytes()).hexdigest() in skip:
                    continue
                reused.add(key)
                result.append((state, ids, d))
                c += 1
                if c == n:
                    break
            assert c == n
        return result

    val = cases(34821509, 32)
    test = cases(54673827, 128)
    settings = {}
    validation = []
    for model in ("classical", *graph_names):
        guide = (
            (lambda s, m=model: scorers[m].logits(s[None])[0].numpy())
            if model in scorers
            else None
        )
        configs = (
            [("pair_both", 0, "all")]
            if model == "classical"
            else [("pair_both", w, "all") for w in (0.25, 0.5, 1.0)]
        )
        scores = []
        for cfg in configs:
            outputs = [
                solve(cube, pdb, table, guide, s, cfg, 8, 3, True, pair)
                for s, _, _ in val
            ]
            rec = dict(
                model=model,
                config=cfg,
                nodes=sum(x["expanded"] for x in outputs),
                seconds=sum(x["seconds"] for x in outputs),
            )
            scores.append(rec)
            validation.append(rec)
        selected = min(scores, key=lambda r: (r["nodes"], r["seconds"]))
        print(selected, flush=True)
        settings[model] = selected
    (HERE / "results/contact_selection.json").write_text(
        json.dumps(validation, indent=2) + "\n"
    )
    classical = min(("classical", "bonds", "frame"), key=lambda m: settings[m]["nodes"])
    rows = []
    with (HERE / "results/contact_paths.jsonl").open("w") as out:
        for case, (s, ids, d) in enumerate(test):
            row = dict(
                case=case + 1,
                walk_length=d,
                start=color_string(s),
                scramble=" ".join(encode_move(cube.moves[a]) for a in ids),
            )
            models = list(settings)
            shift = case % len(models)
            for model in models[shift:] + models[:shift]:
                guide = (
                    (lambda s, m=model: scorers[m].logits(s[None])[0].numpy())
                    if model in scorers
                    else None
                )
                v = solve(
                    cube,
                    pdb,
                    table,
                    guide,
                    s,
                    settings[model]["config"],
                    8,
                    3,
                    True,
                    pair,
                )
                path = v.pop("ids")
                assert cube.is_solved(replay(cube, s, path))
                row[model] = dict(
                    **v,
                    length=len(path),
                    solution=" ".join(encode_move(cube.moves[a]) for a in path),
                )
            lengths = {row[m]["length"] for m in models}
            assert len(lengths) == 1 and shortest_verified(
                cube, table, s, lengths.pop()
            )
            print(json.dumps(row), file=out, flush=True)
            rows.append(row)
            if (case + 1) % 64 == 0:
                print("contact", case + 1, flush=True)
    results = {}
    for model in settings:
        for ref in {classical, "classical", "4d_node"}:
            if ref == model:
                continue
            paired = [
                dict(walk_length=r["walk_length"], classical=r[ref], graph=r[model])
                for r in rows
            ]
            results[f"{model}_vs_{ref}"] = bootstrap(
                paired, np.random.default_rng(43129)
            )
    (HERE / "results/contact_summary.json").write_text(
        json.dumps(
            dict(selected=settings, strongest_classical=classical, comparisons=results),
            indent=2,
        )
        + "\n"
    )
    print("4d vs top", results.get(f"4d_graph_vs_{classical}"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    main(p.parse_args().root.resolve())
