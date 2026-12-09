"""Confirm cached GNN vs tuned classical priorities, with independent 3D-only models."""

import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from benchmark import CubieTables, load_modules, exclude
from cached import Priorities, RootFeatures, cached_beam, dataset, fit
from perimeter3 import ball3


HERE = Path(__file__).resolve().parent


def run(root, out):
    color, encode, load, replay, sample, *_ = load_modules(root)
    Cube = load(root / "cubetransfer.zip")
    torch.set_num_threads(1)
    src = Cube("333")
    pg = CubieTables(src)
    geo3 = RootFeatures(src, pg)
    seen3 = set()
    tr = dataset(geo3, 4096, 183911, seen3)
    val = dataset(geo3, 512, 981974, seen3)
    weights = {}
    for mode in ("graph", "node"):
        net, loss = fit(geo3, tr, val, mode == "node")
        params = net.state_dict()
        torch.save(params, out / f"cache_3d_{mode}.pt")
        weights["source_" + mode] = {k: v for k, v in params.items() if k != "adj"}
    cube = Cube("3333")
    pdb = CubieTables(cube)
    geo = RootFeatures(cube, pdb)
    tail = ball3(cube)
    nets = {}
    for mode in ("graph", "node"):
        net = Priorities(geo.static, mode == "node")
        net.load_state_dict(
            torch.load(out / f"cache_{mode}.pt", weights_only=True, map_location="cpu")
        )
        nets[mode] = net.eval()
    for mode, w in weights.items():
        net = Priorities(geo.static, mode.endswith("_node"))
        status = net.load_state_dict(w, strict=False)
        assert status.missing_keys == ["adj"] and not status.unexpected_keys
        nets[mode] = net.eval()
    # Retrieve 4D training/validation root identities without depending on model output.
    seen = set()
    dataset(geo, 4096, 183911, seen)
    dataset(geo, 512, 981974, seen)
    hashes = exclude(root, 4)
    palette = "aAbBcCdD"
    for fn in [
        "paths_4d.jsonl",
        "validation_4d.jsonl",
        "strong_test.jsonl",
        "cache_test.jsonl",
    ]:
        for line in (out / fn).read_text().splitlines():
            r = json.loads(line)
            seen.add(bytes(palette.index(c) for c in r["start"]))
    groups = {}
    for part, n, seed in [("validation", 24, 40128713), ("test", 128, 58401739)]:
        rows = []
        for k in (6, 8, 10):
            got = 0
            for state, word in sample(cube, k, n + 96, seed):
                state = state.astype(np.uint8)
                key = state.tobytes()
                if key in seen or hashlib.sha256(key).hexdigest() in hashes:
                    continue
                seen.add(key)
                got += 1
                r = dict(
                    case=len(rows) + 1,
                    walk=k,
                    start=color(state),
                    scramble=" ".join(encode(cube.moves[a]) for a in word),
                    methods={},
                )
                rows.append((state, r))
                if got == n:
                    break
            assert got == n
        groups[part] = rows

    def trial(part, mode, width):
        name = f"{mode}_w{width}"
        wins = cost = nodes = 0
        for s, r in groups[part]:
            if name not in r["methods"]:
                sol, n, t = cached_beam(
                    cube, pdb, geo, nets.get(mode), tail, s, width, mode
                )
                if sol is not None:
                    assert np.array_equal(replay(cube, s, sol), cube.solved)
                r["methods"][name] = dict(
                    solution=None
                    if sol is None
                    else " ".join(encode(cube.moves[a]) for a in sol),
                    expanded=n,
                    cpu_seconds=t,
                )
            el = r["methods"][name]
            wins += el["solution"] is not None
            nodes += el["expanded"]
            cost += el["cpu_seconds"]
        print(part, mode, width, wins, nodes, round(cost, 2), flush=True)
        return wins, -nodes, cost

    classic = [
        f"classic:{alpha}:{ex}:{t}"
        for alpha in (-1, 0, 1)
        for ex in (1, 2)
        for t in ("no", "yes")
    ]
    # Include the cheaper specializations for equal-weight sums in the timing comparison.
    classic = ["sum", "square"] + [
        m for m in classic if m not in ("classic:0:1:no", "classic:0:2:no")
    ]
    vals = {m: trial("validation", m, 32) for m in classic}
    best = max(vals, key=lambda k: vals[k][:2])
    target = trial("validation", "graph", 32)[2]
    choices = {}
    for w in (16, 24, 32, 40, 48, 64):
        v = trial("validation", best, w)
        if v[2] <= target:
            choices[w] = v
    width = (
        max(choices, key=lambda w: (choices[w][0], -choices[w][2])) if choices else 16
    )
    meta = dict(best=best, width=width, graph_validation_cpu=target)
    (out / "cache_confirmation_selection.json").write_text(
        json.dumps(meta, indent=2) + "\n"
    )
    for mode in ("graph", "node", "source_graph", "source_node", "sum", "square", best):
        trial("test", mode, 32)
    trial("test", best, width)
    for part, rows in groups.items():
        (out / f"cache_confirmation_{part}.jsonl").write_text(
            "".join(json.dumps(r) + "\n" for _, r in rows)
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    a = p.parse_args()
    run(a.root.resolve(), a.out)
