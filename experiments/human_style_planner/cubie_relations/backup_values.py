"""Use the cubie value model on one or two plies of the same small pattern bank."""

import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from observations import HERE, ROOT, TRANS
from value_observations import state_observations, tables
from values import ValueNet
from memory_classic import SECOND

sys.path.insert(0, str(ROOT / "pattern_witness"))
from score import cluster


def main(a):
    torch.set_num_threads(2)
    tabs = tables()
    files = [p for p in a.out.glob("v_*.json") if p.stem.split("-")[0] in a.mode]
    models = {}
    for p in files:
        meta = json.loads(p.read_text())
        kind = meta["kind"]
        width = meta["width"]
        ck = torch.load(p.with_suffix(".pt"), weights_only=True, map_location="cpu")
        net = ValueNet(kind, width)
        net.load_state_dict(ck["state"])
        models[kind] = net.to(a.device).eval()
    if not models:
        raise ValueError("No trained value model present")
    weights = [0, 0.05, 0.15, 0.35, 0.7, 1.5]
    choice = {}
    res = {}
    for part in a.parts:
        ar = np.load((a.cache if part == "fresh" else a.labels) / f"{part}-labels.npz")
        s, y = ar["s"], ar["y"]
        pred = {k: [] for k in models}
        for i in range(0, len(s), 32):
            ss = s[i : i + 32]
            c = TRANS[np.arange(6), np.arange(18)[:, None], ss[:, None, :]]
            grand = TRANS[np.arange(6), SECOND[:, :, None], c[:, :, None, :]]
            merged = np.concatenate([c[:, :, None, :], grand], axis=2).reshape(-1, 6)
            data = state_observations(merged, tabs)
            data = torch.as_tensor(data, device=a.device)
            with torch.inference_mode():
                for kind, model in models.items():
                    vec = []
                    for chunk in data.split(2304):
                        gap = model(chunk).softmax(-1) @ torch.arange(
                            7, device=a.device, dtype=torch.float32
                        )
                        vec.append(chunk[:, 27:].amax(1) + gap)
                    val = torch.cat(vec).cpu().numpy().reshape(len(ss), 18, 16)
                    raw = val[:, :, 0]
                    two = val[:, :, 1:].min(-1)
                    values = weights if part == "validation" else [choice[kind]]
                    pred[kind].append(
                        np.stack([(two + t * raw).argmin(1) for t in values], axis=-1)
                    )
        report = {}
        hits = {}
        allpred = {}
        for kind, pp in pred.items():
            allp = np.concatenate(pp)
            z = y[np.arange(len(y))[:, None], allp].mean(0)
            if part == "validation":
                j = int(z.argmax())
                choice[kind] = weights[j]
            else:
                j = 0
            pr = allp[:, j]
            allpred[kind] = pr
            hits[kind] = y[np.arange(len(y)), pr].astype(int)
            report[kind] = float(z[j])
        _, inv = np.unique(
            np.load(a.labels / "meta.npz")["competitions"]
            if part == "extra"
            else np.arange(len(s)),
            return_inverse=True,
        )
        for name, fp in [
            ("two_ply_classical", a.out / f"{part}_rows.npz"),
            ("three_ply_classical", a.cache / f"{part}-deepclassic.npy"),
        ]:
            if fp.exists():
                pre = np.load(fp)
                p = pre["classical"] if fp.suffix == ".npz" else pre
                hits[name] = y[np.arange(len(y)), p].astype(int)
                report[name] = float(hits[name].mean())
        res[part] = dict(
            n=len(s),
            accuracy=report,
            paired={
                x: cluster(hits["v_graph"] - v, inv)
                for x, v in hits.items()
                if x != "v_graph"
            }
            if "v_graph" in hits
            else {},
        )
        print(part, report, choice, flush=True)
        np.savez_compressed(a.out / f"{a.tag}_{part}.npz", **allpred)
    (a.out / f"{a.tag}_value.json").write_text(
        json.dumps(dict(weights=choice, panels=res), indent=2) + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--labels", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--tag", default="backup")
    p.add_argument("--mode", nargs="+", default=["v_graph", "v_mlp"])
    p.add_argument(
        "--parts", nargs="+", default=["validation", "extra", "official", "fresh"]
    )
    p.add_argument("--device", default="cpu")
    with threadpool_limits(limits=2):
        main(p.parse_args())
