"""Fresh 5D test of the source-only active-axis design, plus a deep walk stress test."""

import argparse
import json
from pathlib import Path

import torch
from patch import DEFAULT_ARCHIVE, HERE, MovePatches, PatchNet, PatchPolicy
from controls import MeanLinear
from puzzle import load_engine, sample, color_string, encode_move
from search import beam, pack, perimeter


def weights():
    rank = PatchNet()
    rank.load_state_dict(
        torch.load(HERE / "results/source_0.pt", weights_only=True, map_location="cpu")
    )
    linear = MeanLinear()
    with torch.no_grad():
        linear.head.weight.copy_(
            torch.tensor(json.loads((HERE / "results/controls.json").read_text())["weights"])
        )
    return rank.eval(), linear.eval()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    Cube = load_engine(ap.parse_args().archive)
    torch.set_num_threads(1)
    rank, linear = weights()
    seen = {
        json.loads(l)["start"]
        for l in (HERE / "results/patch_paths.jsonl").read_text().splitlines()
    }
    with (HERE / "results/confirmation_paths.jsonl").open("w") as f:
        for d, k, n, seed, cap, width in [(5, 6, 96, 973102, 8, 4)] + [
            (d, k, 8, 731905, 24, 8) for d in (3, 4, 5) for k in (20, 80)
        ]:
            cube = Cube("3" * d)
            geo = MovePatches(cube)
            tails = perimeter(cube)
            scorers = {"axes_0": PatchPolicy(rank, geo, True)}
            if k == 6:
                scorers.update(
                    {
                        "all_0": PatchPolicy(rank, geo, False),
                        "linear": PatchPolicy(linear, geo, True),
                    }
                )
            done = 0
            for state, word in sample(cube, k, n + 16, seed):
                start = color_string(state)
                if k == 6 and start in seen:
                    continue
                row = dict(
                    dimension=d,
                    walk_length=k,
                    width=width,
                    cap=cap,
                    start=start,
                    scramble=" ".join(encode_move(cube.moves[a]) for a in word),
                    methods={},
                )
                for name, policy in scorers.items():
                    a, b, expanded = beam(cube, state, policy, "patch", tails, cap, width=width)
                    row["methods"][name] = pack(cube, state, a, expanded)
                    if k != 6:
                        row["methods"][name + "_perimeter"] = pack(cube, state, b, expanded)
                f.write(json.dumps(row) + "\n")
                done += 1
                if done == n:
                    break
            assert done == n
            f.flush()
            print(d, k, done, flush=True)


if __name__ == "__main__":
    main()
