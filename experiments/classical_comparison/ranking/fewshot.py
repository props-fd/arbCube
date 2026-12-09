"""Few-shot target training of a 3D-pretrained two-ply search-graph network."""

import argparse
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from scores import SearchGNN, score1, target_loss
from transfer import features
from oracle import Oracle

HERE = Path(__file__).resolve().parent


def run(repo, tmp):
    sys.path.insert(0, str(repo / "experiments/dimension_transfer/solutions"))
    from puzzle import load_engine, encode_move, color_string, witnesses

    cube = load_engine(repo / "cubetransfer.zip")("3333")
    oracle = Oracle(cube)
    torch.set_num_threads(1)
    ds = np.load(HERE / "results/cases.npz")
    states = list(ds["states"])
    good = list(ds["good"])
    splits = list(ds["split"])
    depth = list(ds["depth"])
    seen = {v.tobytes() for v in states}
    extra = []
    for d in (4, 5, 6):
        rng = np.random.default_rng([3806271, d])
        count = 0
        while count < 128:
            ss, mm = cube.walks(48, d, rng)
            for s, m in zip(ss[:, -1], mm):
                v = s.astype("uint8")
                key = v.tobytes()
                if key in seen or not all(witnesses(cube, v)):
                    continue
                k, g = oracle.label(v, d)
                if k != d:
                    continue
                seen.add(key)
                count += 1
                states.append(v)
                good.append(g)
                splits.append("fresh")
                depth.append(d)
                extra.append(
                    dict(
                        depth=d,
                        case=count,
                        scramble=" ".join(encode_move(cube.moves[a]) for a in m),
                        start=color_string(v),
                        optimal_first=[encode_move(cube.moves[a]) for a in np.flatnonzero(g)],
                    )
                )
                if count == 128:
                    break
    with (HERE / "results/fewshot_cases.jsonl").open("w") as out:
        for r in extra:
            print(json.dumps(r, separators=(",", ":")), file=out)
    states, good, splits, depth = map(np.asarray, (states, good, splits, depth))
    y = torch.from_numpy(good.astype("float32"))
    y /= y.sum(1, keepdim=True)
    raw = features(cube, states, tmp, 4)
    mask = np.arange(48)[None, :] != cube.inv[:, None]
    maskt = torch.from_numpy(mask)
    tests = np.flatnonzero((splits == "test") | (splits == "fresh"))
    score = {}
    # Sum of squared oriented-cubie costs (feature 2), corrected for averaging.
    leaf = np.rint(raw[2][tests, :, :, 2] * len(cube.slots)).astype(np.int32)
    leaf[:, ~mask] = 2**24
    parent = np.rint(raw[1][tests, :, 2] * len(cube.slots)).astype(np.int32)
    score["pdb"] = score1(-leaf.min(2) * 10000 - parent, good[tests])
    src = torch.load(HERE / "results/gnn_source3.pt", weights_only=True)["net"]
    for seed in (6029, 2149):
        rng = np.random.default_rng(seed)
        pool = [
            rng.permutation(np.flatnonzero((splits == "train") & (depth == d))) for d in (4, 5, 6)
        ]
        val = np.concatenate(
            [
                rng.choice(
                    np.flatnonzero((splits == "validation") & (depth == d)), 32, replace=False
                )
                for d in (4, 5, 6)
            ]
        )
        for n in (48, 192):
            train = np.concatenate([v[: n // 3] for v in pool])
            mu = raw[1][train].mean((0, 1))
            std = np.maximum(0.005, raw[1][train].std((0, 1)))

            def get(ix):
                return tuple(torch.from_numpy((v[ix] - mu) / std) for v in raw)

            for mode in ("3d", "scratch"):
                torch.manual_seed(seed)
                model = SearchGNN(20)
                random = np.random.default_rng(seed)
                if mode == "3d":
                    model.load_state_dict(src)
                opt = torch.optim.AdamW(model.parameters(), lr=0.001)
                best = 1e9
                checkpoint = None
                for epoch in range(18):
                    model.train()
                    for ix in np.array_split(random.permutation(train), max(1, len(train) // 16)):
                        logits = model(*get(ix), maskt)
                        loss = target_loss(logits, y[ix])
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    model.eval()
                    with torch.no_grad():
                        v = target_loss(
                            torch.cat([model(*get(ix), maskt) for ix in np.array_split(val, 8)]),
                            y[val],
                        ).item()
                    if v < best:
                        best = v
                        checkpoint = {k: a.detach().clone() for k, a in model.state_dict().items()}
                model.load_state_dict(checkpoint)
                label = f"{mode}_{n}_{seed}"
                if mode == "3d" and n == 192:
                    torch.save(
                        dict(
                            net=checkpoint, mean=torch.from_numpy(mu), scale=torch.from_numpy(std)
                        ),
                        HERE / f"results/fewshot_{label}.pt",
                    )
                with torch.no_grad():
                    out = torch.cat(
                        [model(*get(i), maskt) for i in np.array_split(tests, 96)]
                    ).numpy()
                score[label] = score1(out, good[tests])
                print(
                    label,
                    [(s, score[label][splits[tests] == s].mean()) for s in ("test", "fresh")],
                    flush=True,
                )
    np.savez_compressed(
        HERE / "results/fewshot.npz", depth=depth[tests], split=splits[tests], **score
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, default=HERE.parents[2])
    a = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="ranking-small-") as d:
        run(a.repo.resolve(), Path(d))
