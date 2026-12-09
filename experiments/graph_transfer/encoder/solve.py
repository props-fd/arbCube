"""Solve an input state with a frozen 3D cubie encoder and a saved hypercube readout."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

from relation import cycle
from transfer import HERE, MODES, SEEDS, FeatureMap, Policy, prepare_imports


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study", type=Path, required=True)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--dimension", type=int, required=True, choices=(4, 5))
    p.add_argument("--seed", type=int, default=SEEDS[0], choices=SEEDS)
    p.add_argument(
        "--mode", choices=(*MODES, "source_cycled", "random_cycled"), default="source"
    )
    inp = p.add_mutually_exclusive_group(required=True)
    inp.add_argument("--state", help="signed-axis sticker colors in simulator order")
    inp.add_argument("--scramble", help="signed-axis moves separated by spaces")
    a = p.parse_args()
    engine, color, decode, encode, replay = prepare_imports(a.study)
    Cube = engine(a.archive)
    from gnn import GNN, Graph
    from search import beam

    torch.set_num_threads(1)
    cube = Cube("3" * a.dimension)
    if a.scramble is not None:
        state = replay(cube, cube.solved, [decode(t, cube) for t in a.scramble.split()])
    else:
        palette = "aAbBcCdDeE"[: 2 * a.dimension]
        if len(a.state) != len(cube.solved) or any(c not in palette for c in a.state):
            p.error("wrong color alphabet or sticker count")
        state = np.array([palette.index(c) for c in a.state], dtype=np.uint8)
        if not np.array_equal(
            np.bincount(state, minlength=2 * cube.d), np.bincount(cube.solved)
        ):
            p.error("invalid color counts")
    g = Graph(cube, "cpu")
    torch.manual_seed(a.seed)
    net = GNN().eval()
    if a.mode.startswith("source"):
        net.add_puzzle("333")
        with zipfile.ZipFile(a.archive) as f:
            net.load_state_dict(
                torch.load(
                    io.BytesIO(f.read("cubetransfer/out_slot/gnn_333.pt")),
                    weights_only=True,
                    map_location="cpu",
                )
            )
    if a.mode.endswith("_cycled"):
        net = cycle(net)
        model_path = a.out / f"relation_readouts_{cube.d}d_seed{a.seed}.npz"
        key = a.mode
    else:
        model_path = a.out / f"readouts_{cube.d}d.npz"
        key = f"{a.seed}_{a.mode}"
    with np.load(model_path) as weights:
        w = torch.from_numpy(weights[key])
    fmap = FeatureMap(g, a.mode, net, a.seed + 21001)
    policy = Policy(fmap, w)

    class Adapter:
        def logits(self, states, _):
            return policy.logits(states)

    goal = {cube.solved.astype(np.uint8).tobytes(): ()}
    solution, _, expanded = beam(cube, state, Adapter(), None, goal, 8, width=4)
    result = {
        "dimension": cube.d,
        "seed": a.seed,
        "mode": a.mode,
        "start": color(state),
        "expanded": expanded,
        "solved": solution is not None,
        "solution": None,
    }
    if solution is not None:
        ids = solution[0]
        assert cube.is_solved(replay(cube, state, ids))
        result.update(
            solution=" ".join(encode(cube.moves[k]) for k in ids), length=len(ids)
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
