"""Evaluate controls sequentially; the C++ engine holds a single current table family."""

from pathlib import Path
import argparse, json
import numpy as np
import torch


def run(root, out, run_name):
    from classical_live import init_policy
    from symmetry_policy import init_policy as sg

    src = np.load(root)
    out.mkdir(exist_ok=True, parents=True)
    b = np.repeat(src["board"], 4)
    g = np.tile(np.arange(4), len(src["board"]))
    x = src["x"].reshape(-1, 6, 7, 2)
    y = src["y"].reshape(-1, 6)
    if run_name in ("sym_graph", "sym_shared", "sym_rewired"):
        model = sg(Path(__file__).resolve().parent / "sym" / (run_name[4:] + ".pt"))
    else:
        model = init_policy(run_name)
    all_scores = np.vstack(
        [
            model(b[i : i + 256], g[i : i + 256], x[i : i + 256])
            for i in range(0, len(b), 256)
        ]
    )
    np.save(out / (run_name + ".npy"), all_scores.astype("f4"))
    hits = y[np.arange(len(y)), all_scores.argmax(1)]
    r = dict(correct=int(hits.sum()), n=len(hits), accuracy=float(hits.mean()))
    (out / (run_name + ".json")).write_text(json.dumps(r, indent=2))
    print(run_name, r, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    p = argparse.ArgumentParser()
    p.add_argument("panel", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("kind")
    a = p.parse_args()
    run(a.panel, a.out, a.kind)
