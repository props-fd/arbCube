"""Complete solutions on the fresh 4D exact-depth suite with the transferred GNN."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from features import Featurizer
from rollout import FrontierFinish, classical_square, table
from scores import SearchGNN
from transfer import descriptor

HERE = Path(__file__).resolve().parent


def run(repo):
    sys.path.insert(0, str(repo / "experiments/dimension_transfer/solutions"))
    from puzzle import load_engine, decode_move, encode_move, replay, color_string

    torch.set_num_threads(1)
    cube = load_engine(repo / "cubetransfer.zip")("3333")
    mask = torch.from_numpy(np.arange(cube.M)[None, :] != cube.inv[:, None])
    feature = Featurizer(cube)
    finish = FrontierFinish(cube, table(cube, 3))
    rows = [json.loads(l) for l in (HERE / "results/fewshot_cases.jsonl").read_text().splitlines()]
    for r in rows:
        r["paths"] = {}
    starts = np.stack(
        [
            replay(cube, cube.solved, [decode_move(w, cube) for w in r["scramble"].split()]).astype(
                "uint8"
            )
            for r in rows
        ]
    )
    assert all(color_string(s) == r["start"] for s, r in zip(starts, rows))
    out_metrics = {}
    for name in ("classical", "fewshot_3d_192_6029", "fewshot_3d_192_2149"):
        if name != "classical":
            ck = torch.load(HERE / f"results/{name}.pt", weights_only=True)
            model = SearchGNN(20)
            model.load_state_dict(ck["net"])
            model.eval()
            mean = ck["mean"].numpy()
            scale = ck["scale"].numpy()
        states = starts.copy()
        paths = [[] for r in rows]
        seen = [{s.tobytes()} for s in states]
        pending = set(range(len(rows)))
        begin = time.perf_counter()
        for depth in range(9):
            active = []
            for i in sorted(pending):
                budget = rows[i]["depth"] + 2 - depth
                tail = finish(states[i], budget)
                if tail is not None:
                    p = paths[i] + list(tail)
                    assert cube.is_solved(replay(cube, starts[i], p))
                    rows[i]["paths"][name] = " ".join(encode_move(cube.moves[a]) for a in p)
                    pending.remove(i)
                elif budget <= 0:
                    rows[i]["paths"][name] = None
                    pending.remove(i)
                else:
                    active.append(i)
            if not active:
                break
            for ix in np.array_split(active, int(np.ceil(len(active) / 8))):
                if name == "classical":
                    score = classical_square(feature, states[ix])
                else:
                    inputs = [
                        torch.from_numpy((descriptor(raw, cube) - mean) / scale)
                        for raw in feature(states[ix])
                    ]
                    with torch.no_grad():
                        score = model(*inputs, mask).numpy()
                for i, rank in zip(ix, np.argsort(-score, axis=1, kind="stable")):
                    for a in rank:
                        nxt = states[i, cube.gather[a]]
                        if nxt.tobytes() not in seen[i]:
                            seen[i].add(nxt.tobytes())
                            states[i] = nxt
                            paths[i].append(a)
                            break
        assert not pending
        out_metrics[name] = dict(seconds=time.perf_counter() - begin)
        for d in (4, 5, 6):
            v = [r["paths"][name] for r in rows if r["depth"] == d]
            out_metrics[name][d] = dict(
                solves=sum(s is not None for s in v),
                optimal=sum(s is not None and len(s.split()) == d for s in v),
            )
        print(name, out_metrics[name], flush=True)
    with (HERE / "results/fewshot_paths.jsonl").open("w") as out:
        for r in rows:
            print(json.dumps(r, separators=(",", ":")), file=out)
    (HERE / "results/fewshot_paths.json").write_text(json.dumps(out_metrics, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, default=HERE.parents[2])
    run(p.parse_args().repo.resolve())
