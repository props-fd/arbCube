"""Measure parent changes and verify that sibling order alone preserves trained graph predictions."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from models import TreePolicy

HERE = Path(__file__).resolve().parent


def run(cache, output):
    p = HERE / "results"
    selected = json.loads((p / "summary.json").read_text())["selected"]
    d = torch.load(
        p / (selected["tree"] + ".pt"), map_location="cpu", weights_only=True
    )
    model = TreePolicy(d["kind"], d["width"], d["depth"])
    model.load_state_dict(d["state"])
    model.eval()
    rewire = torch.load(
        p / "rewired_d3_w20_s718.pt", map_location="cpu", weights_only=True
    )["state"]["perm"].numpy()
    roots = np.repeat(np.arange(18), 15)
    wrong = int(np.sum(roots != roots[rewire]))
    g = np.random.default_rng(1590)
    data = np.load(cache / "official_tree.npy", mmap_mode="r")
    # Arbitrary sibling permutations can differ under every individual root and across each board.
    permutations = np.argsort(g.random((len(data), 18, 15)), axis=2)
    other = np.take_along_axis(data, permutations[..., None], axis=2)
    with torch.inference_mode():
        a = torch.cat([model(torch.tensor(c)) for c in np.array_split(data, 8)]).numpy()
        b = torch.cat(
            [model(torch.tensor(c)) for c in np.array_split(other, 8)]
        ).numpy()
    diff = float(np.abs(a - b).max())
    assert np.array_equal(a.argmax(1), b.argmax(1)) and diff < 2e-5
    info = dict(
        learned_messages=270,
        rerouted_to_different_first_turn=wrong,
        kept_original_parent=270 - wrong,
        sibling_order_cases=len(a),
        changed_winning_moves=0,
        maximum_logit_difference=diff,
        turns_evaluated_per_rank_call=[18, 270, 4050],
    )
    output.write_text(json.dumps(info, indent=2) + "\n")
    print(info)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, default=HERE / "results/routing.json")
    a = p.parse_args()
    torch.set_num_threads(1)
    run(a.cache, a.output)
