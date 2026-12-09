"""Find and replay complete target solutions with the 3D-trained graph controls."""

import argparse
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent


def run(study, archive, cases, variants, seeds):
    sys.path.insert(0, str(study.resolve() / "patches"))
    from patch import MovePatches, PatchNet, PatchPolicy
    from puzzle import color_string, decode_move, load_engine, replay, witnesses
    from search import beam, pack

    Cube = load_engine(archive)
    records = [json.loads(line) for line in cases.read_text().splitlines()]
    torch.set_num_threads(1)
    for dimension in sorted({r["dimension"] for r in records}):
        cube = Cube("3" * dimension)
        geometry = MovePatches(cube)
        data = []
        for case in (r for r in records if r["dimension"] == dimension):
            word = [decode_move(t, cube) for t in case["scramble"].split()]
            state = replay(cube, cube.solved, word)
            assert len(word) == case["walk_length"] == 6
            assert color_string(state) == case["start"] and all(witnesses(cube, state))
            data.append((case, state))
        assert len(data) == 128 and len({case["start"] for case, _ in data}) == 128
        for variant in variants:
            for seed in seeds:
                model = PatchNet()
                model.load_state_dict(
                    torch.load(HERE / f"results/{variant}_{seed}.pt", weights_only=True)
                )
                policy = PatchPolicy(model.eval(), geometry, True)
                path = HERE / f"results/{dimension}d_{variant}_{seed}.jsonl"
                with path.open("w") as writer:
                    solved = 0
                    for case, state in data:
                        found, _, n = beam(cube, state, policy, None, {}, 8, width=4)
                        result = pack(cube, state, found, n)
                        solved += found is not None
                        row = dict(case, variant=variant, seed=seed, **result)
                        writer.write(json.dumps(row) + "\n")
                print(dimension, variant, seed, solved, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior-study", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--cases", type=Path, default=HERE.parent / "cases.jsonl")
    parser.add_argument(
        "--topologies",
        nargs="+",
        choices=["self", "rewired", "grid"],
        default=["self", "rewired"],
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = parser.parse_args()
    run(args.prior_study, args.archive, args.cases, args.topologies, args.seeds)
