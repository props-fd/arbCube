"""Larger test of quantized contact messages versus optimized classical IDA*."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from run import shortest_verified
from solver import solve

HERE = Path(__file__).resolve().parent


def main(root):
    sys.path.insert(0, str(root / "experiments/dimension_transfer/solutions"))
    from puzzle import color_string, encode_move, load_engine, replay, sample

    sys.path.insert(0, str(HERE.parent / "bonds"))
    from compact import CompactSearch

    torch.set_num_threads(1)
    cube = load_engine(root / "cubetransfer.zip")("3333")
    engine = CompactSearch(cube)

    @torch.inference_mode()
    def full(s):
        return engine.models["4d_graph"](
            torch.from_numpy(engine.fast.describe(s[None]))
        )[0].numpy()

    def score(tag):
        if tag == "4d_graph":
            return full
        if tag in engine.single:
            return lambda s: engine.native_score(s[None], tag)[0]
        if tag == "frame":
            return lambda s: engine.fast.describe(s[None], False)[0, :, 0]
        if tag == "bonds":
            return lambda s: engine.fast.describe(s[None], False)[0].sum(-1)
        return lambda s: engine.fast.describe(s[None], False)[0] @ engine.cost[tag]

    warm = cube.walks(1, 5, np.random.default_rng(1000))[0][0, -1].astype(np.uint8)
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
            "practical_paths.jsonl",
        )
    ]
    files += list((HERE.parent / "bonds/results").glob("*paths.jsonl")) + [
        root / "experiments/graph_transfer/cases.jsonl"
    ]
    for p in files:
        for l in p.read_text().splitlines():
            row = json.loads(l)
            if "start" in row:
                blocked.add(row["start"])

    def draw(seed, n):
        data = []
        for d in (6, 7):
            count = 0
            for s, ids in sample(cube, d, n + 96, seed):
                s = s.astype(np.uint8)
                key = color_string(s)
                if key in blocked or hashlib.sha256(s.tobytes()).hexdigest() in gids:
                    continue
                blocked.add(key)
                data.append((s, ids, d))
                count += 1
                if count == n:
                    break
            assert count == n
        return data

    val = draw(69107623, 32)
    test = draw(36079013, 512)

    def one(s, guide):
        return solve(
            cube,
            engine.p,
            engine.goal,
            guide,
            s,
            ("square", 1, "all"),
            8,
            3,
            True,
            engine.pair,
        )

    validation = {}
    for h in ("bonds", "edge", "local", "rigid", "frame"):
        guide = score(h)
        rows = [one(s, guide) for s, _, _ in val]
        validation[h] = dict(
            nodes=sum(v["expanded"] for v in rows),
            seconds=sum(v["seconds"] for v in rows),
        )
    hand = min(
        validation, key=lambda k: (validation[k]["nodes"], validation[k]["seconds"])
    )
    labels = [hand, "4d_compact1", "3d_compact1", "4d_graph", "4d_nocontext"]
    print("classical", hand, validation, flush=True)
    guides = {k: score(k) for k in labels}
    for f in guides.values():
        one(warm, f)
    rows = []
    with (HERE / "results/compact_paths.jsonl").open("w") as out:
        for case, (s, ids, d) in enumerate(test):
            record = dict(
                case=case + 1,
                walk_length=d,
                start=color_string(s),
                scramble=" ".join(encode_move(cube.moves[a]) for a in ids),
            )
            order = labels[case % len(labels) :] + labels[: case % len(labels)]
            for repeat in range(3):
                if repeat == 2:
                    order = order[2:] + order[:2]
                for k in order if repeat != 1 else order[::-1]:
                    v = one(s, guides[k])
                    ids = v.pop("ids")
                    if repeat == 0:
                        assert cube.is_solved(replay(cube, s, ids))
                        record[k] = dict(
                            **v,
                            length=len(ids),
                            solution=" ".join(encode_move(cube.moves[a]) for a in ids),
                            times=[v["seconds"]],
                        )
                    else:
                        assert record[k]["expanded"] == v["expanded"]
                        record[k]["times"].append(v["seconds"])
            lengths = {record[k]["length"] for k in labels}
            assert len(lengths) == 1 and shortest_verified(
                cube, engine.goal, s, lengths.pop()
            )
            for k in labels:
                record[k]["seconds"] = float(np.median(record[k]["times"]))
            print(json.dumps(record), file=out, flush=True)
            rows.append(record)
            if (case + 1) % 128 == 0:
                print(case + 1, flush=True)
    contrast = {}
    rng = np.random.default_rng(186432)
    means = {}
    for k in labels:
        means[k] = {
            m: float(np.mean([r[k][m] for r in rows])) for m in ("expanded", "seconds")
        }
        if k == hand:
            continue
        contrast[k] = {}
        for m in ("expanded", "seconds"):
            raw = np.array([[r[hand][m], r[k][m]] for r in rows])
            samples = []
            for _ in range(16):
                ix = np.column_stack(
                    [
                        rng.integers(0, 512, (512, 512)),
                        rng.integers(512, 1024, (512, 512)),
                    ]
                )
                sums = raw[ix].sum(1)
                samples.extend(100 * (1 - sums[:, 1] / sums[:, 0]))
            contrast[k][m] = dict(
                reduction_percent=float(100 * (1 - raw[:, 1].sum() / raw[:, 0].sum())),
                ci95=np.quantile(samples, [0.025, 0.975]).tolist(),
                ci97_5=np.quantile(samples, [0.0125, 0.9875]).tolist(),
                wins=int((raw[:, 1] < raw[:, 0]).sum()),
                losses=int((raw[:, 1] > raw[:, 0]).sum()),
                ties=int((raw[:, 1] == raw[:, 0]).sum()),
                medians=np.median(raw, axis=0).tolist(),
            )
    info = dict(
        n=len(rows),
        chosen_classical=hand,
        validation=validation,
        means=means,
        compared_to_hand=contrast,
        distances=dict(Counter(r[hand]["length"] for r in rows)),
    )
    (HERE / "results/compact_summary.json").write_text(
        json.dumps(info, indent=2) + "\n"
    )
    print(means, contrast["4d_compact1"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    main(p.parse_args().root.resolve())
