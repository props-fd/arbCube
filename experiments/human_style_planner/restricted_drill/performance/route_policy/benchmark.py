"""Compare complete physical solve trajectories under the same stopping rule and no fallback."""

import argparse
import gzip
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import torch
from threadpoolctl import threadpool_limits


def main(a):
    drill = a.drill.resolve()
    perf = drill / "performance"
    macro = perf / "macro"
    sys.path[:0] = list(map(str, [macro, perf / "solutions", drill, perf / "mixed"]))
    from runtime import inference_bank
    from hybrid_plan import bridge
    from features import extractor
    from classical import classical, boosted, tree_features, cost_for, convert
    from train_macro import MacroNet
    from rollout import rollout
    from planner import NAMES, INV
    from transforms import transform_all

    bank, home = inference_bank(drill)
    end = bridge(bank, home, 4)
    extract = extractor(drill)
    from cube import GOAL, apply

    a.out.mkdir(exist_ok=True, parents=True)
    hand = json.loads((macro / "baseline/baseline.json").read_text())
    torch.set_num_threads(2)
    if a.method == "deeper":
        from deeper import engine

        deep = engine(drill)

        def deep_score(b, g):
            v = deep(b, g, 6)
            row = json.loads((macro / "baseline/depth.json").read_text())["6"]
            j = [0, 0.25, 0.5].index(row["weight"])
            return (
                -convert(v[:, :, j, 0] + row["beta"] * v[:, :, j, 1], g) * row["temp"]
            )
    elif a.method in ["classical", "old_boost", "boost"]:
        if a.method == "old_boost":
            model = joblib.load(macro / "baseline/boosted.joblib")
        if a.method == "boost":
            model = joblib.load(a.weights / "boost.joblib")
            sel = json.loads((a.weights / "selection.json").read_text())["selected"]
    else:
        if a.method.startswith("old_"):
            k = a.method[4:]
            net = MacroNet(k, 24)
            net.load_state_dict(
                torch.load(
                    perf / f"cloud/vertex/result/macro/{k}.pt",
                    weights_only=True,
                    map_location="cpu",
                )
            )
        else:
            ck = torch.load(
                a.weights / (a.method + ".pt"), weights_only=True, map_location="cpu"
            )
            net = MacroNet(ck["kind"], ck["width"])
            net.load_state_dict(ck["state"])
        net.eval()

    def score(b, g, unused=None):
        if a.method == "deeper":
            return deep_score(b, g)
        x = extract(b, g)
        if a.method == "classical":
            return classical(x, g, hand["classical"]["validation"][1])
        if a.method == "old_boost":
            return boosted(model, x, g, hand["boosted"]["chosen"][1])
        if a.method == "boost":
            f = tree_features(x, g)
            v = cost_for(g)[0] == 1
            q = np.full(v.shape, -1e5)
            q[v] = (
                -model.predict(f[v])
                if sel["kind"] == "cost"
                else model.decision_function(f[v])
            )
            return q
        with torch.inference_mode():
            return net(torch.from_numpy(x), torch.from_numpy(g.astype("i8")))[0].numpy()

    inv = np.array(INV)
    names = list(NAMES)
    train = np.load(drill / "dataset/train.npz")["board"]
    val = np.load(drill / "dataset/validation.npz")["board"]
    known = set(transform_all(np.r_[train, val]).min(0))
    for panel in a.panels:
        source = drill / "dataset" if panel in ["test", "validation"] else perf / "data"
        z = np.load(source / (panel + ".npz"))
        board = z["board"]
        d = z["d"]
        routes = z["routes"]
        y = z["y"]
        n = len(board)
        if panel == "validation":
            idx = np.arange(min(400, n))
        elif panel == "hard_val":
            idx = np.arange(min(400, n))
        else:
            idx = np.arange(n)
        board, d, routes, y = (v[idx] for v in [board, d, routes, y])
        novel = np.array([s not in known for s in transform_all(board).min(0)])
        b = np.repeat(board, 4)
        g = np.tile(np.arange(4, dtype="u1"), len(board))
        flatd = d.ravel()
        prefix = np.concatenate(
            [
                score(b[i : i + 256], g[i : i + 256]).argmax(1)
                for i in range(0, len(b), 256)
            ]
        )
        hit = y.reshape(-1, 6)[np.arange(len(b)), prefix]
        paths, queries = rollout(bank, end, score, b, g, 24)
        folder = a.out / panel
        folder.mkdir(exist_ok=True)
        lengths = np.array([len(p) if p is not None else -1 for p in paths], dtype="i2")

        def word(moves):
            return " ".join(names[int(m)] for m in moves)

        with gzip.open(folder / (a.method + ".jsonl.gz"), "wt") as f:
            for j, bd in enumerate(board):
                scr = inv[routes[j, 3, : d[j, 3]][::-1]]
                start = apply(GOAL, scr)
                for gg in range(4):
                    i = j * 4 + gg
                    path = paths[i]
                    ref = routes[j, gg, : d[j, gg]]
                    if path is not None:
                        assert (
                            len(path) >= d[j, gg]
                            and all(m % 3 != 1 or gg & (1 << (m // 3)) for m in path)
                            and np.array_equal(apply(start, path), GOAL)
                        )
                    f.write(
                        json.dumps(
                            {
                                "board": int(bd),
                                "grammar": gg,
                                "scramble": word(scr),
                                "solution": None if path is None else word(path),
                                "shortest_reference": word(ref),
                                "first_prediction": names[int(prefix[i])],
                            }
                        )
                        + "\n"
                    )
        np.savez_compressed(
            folder / (a.method + ".npz"),
            board=board,
            d=d,
            first=hit.reshape(-1, 4),
            length=lengths.reshape(-1, 4),
            queries=queries.reshape(-1, 4),
            novel=novel,
        )
        print(
            panel,
            a.method,
            len(b),
            "first",
            int(hit.sum()),
            "solved",
            int((lengths >= 0).sum()),
            "shortest",
            int((lengths == flatd).sum()),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["drill", "weights", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--panels", nargs="+", default=["test", "confirmation"])
    a = p.parse_args()
    with threadpool_limits(2):
        main(a)
