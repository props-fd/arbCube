"""Run the 3D-trained cached graph + pattern database solver on a full 4D puzzle."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from benchmark import CubieTables, load_modules
from cached import Priorities, RootFeatures, cached_beam
from perimeter3 import ball3

HERE = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, required=True, help="arbCube repository root")
    values = p.add_mutually_exclusive_group(required=True)
    values.add_argument(
        "--state", help="216-character signed sticker string in simulator order"
    )
    values.add_argument("--scramble", help="space-separated signed quarter-turns")
    p.add_argument("--training-dimension", type=int, default=3, choices=(3, 4))
    p.add_argument(
        "--method", choices=("graph", "node", "sum", "square", "tuned"), default="graph"
    )
    p.add_argument("--width", type=int, default=32)
    args = p.parse_args()
    root = args.root.resolve()
    if args.width < 1:
        p.error("width must be positive")
    color, encode, load, replay, *_ = load_modules(root)
    from puzzle import decode_move

    cube = load(root / "cubetransfer.zip")("3333")
    torch.set_num_threads(1)
    if args.scramble is not None:
        word = [decode_move(t, cube) for t in args.scramble.split()]
        state = replay(cube, cube.solved, word).astype(np.uint8)
    else:
        pal = "aAbBcCdD"
        if len(args.state) != 216 or any(x not in pal for x in args.state):
            p.error("expected 216 4D stickers")
        state = np.array([pal.index(c) for c in args.state], dtype=np.uint8)
        if not np.array_equal(
            np.bincount(state, minlength=8), np.bincount(cube.solved, minlength=8)
        ):
            p.error("incorrect sticker color counts")
    mode = args.method
    pdb = CubieTables(cube)
    geo = RootFeatures(cube, pdb)
    net = None
    if mode in ("graph", "node"):
        model = (
            "cache_" + ("3d_" if args.training_dimension == 3 else "") + mode + ".pt"
        )
        w = torch.load(HERE / "results" / model, weights_only=True, map_location="cpu")
        # Source/target adjacency is determined by the target geometry.
        net = Priorities(geo.static, mode == "node")
        result = net.load_state_dict(
            {name: val for name, val in w.items() if name != "adj"}, strict=False
        )
        assert result.missing_keys == ["adj"] and not result.unexpected_keys
        net.eval()
    elif mode == "tuned":
        mode = json.loads(
            (HERE / "results/cache_confirmation_selection.json").read_text()
        )["best"]
    ans, n, dt = cached_beam(cube, pdb, geo, net, ball3(cube), state, args.width, mode)
    if ans is not None and not np.array_equal(replay(cube, state, ans), cube.solved):
        raise AssertionError("independent forward replay failed")
    print(
        json.dumps(
            dict(
                dimension=4,
                method=args.method,
                training_dimension=args.training_dimension if net else None,
                start=color(state),
                solved=ans is not None,
                expanded=n,
                cpu_seconds=dt,
                solution=None
                if ans is None
                else " ".join(encode(cube.moves[k]) for k in ans),
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
