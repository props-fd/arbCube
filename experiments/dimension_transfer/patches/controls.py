"""Test what the active-axis representation can do without graph messages on the same starts."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from patch import DEFAULT_ARCHIVE, HERE, MovePatches, PatchPolicy, source_data
from puzzle import load_engine, color_string, encode_move, sample
from search import beam, pack, perimeter


class MeanLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.head = nn.Linear(9, 1, bias=False)

    def forward(self, x):
        return self.head(x.mean((-3, -2))).squeeze(-1)


class Physical(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        # Equal weight on gains in sticker correctness and normalized home distance.
        return self.scale * (x[..., 1] * -1 + x[..., 2] + x[..., 5] - x[..., 6]).mean((-2, -1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    Cube = load_engine(ap.parse_args().archive)
    torch.set_num_threads(1)
    source = Cube("333")
    suites = {
        (d, k): list(sample(Cube("3" * d), k, 48, 513280)) for d in (3, 4, 5) for k in (4, 6, 8)
    }
    excluded = {
        s.astype("uint8").tobytes() for (d, _), cases in suites.items() if d == 3 for s, _ in cases
    }
    train, y = source_data(source, 16384, 1865, excluded)
    val, vy = source_data(source, 2048, 4241, excluded)
    geometry = MovePatches(source)
    pooled = torch.cat(
        [geometry.describe(a, True).mean((-3, -2)) for a in np.array_split(train, 64)]
    )
    vx = torch.cat([geometry.describe(a, True) for a in np.array_split(val, 8)])
    # Convex, full-batch softmax regression on nine mean features. Penalize
    # squared weight norm to select a finite solution for redundant features.
    model = MeanLinear()
    nn.init.zeros_(model.head.weight)
    opt = torch.optim.LBFGS(model.parameters(), max_iter=200, line_search_fn="strong_wolfe")

    def objective():
        opt.zero_grad()
        loss = (
            nn.functional.cross_entropy(model.head(pooled).squeeze(-1), y)
            + 1e-5 * model.head.weight.square().sum()
        )
        loss.backward()
        return loss

    opt.step(objective)
    scales = [1, 2, 4, 8, 16, 32, 64, 128]
    losses = [nn.functional.cross_entropy(Physical(c)(vx), vy).item() for c in scales]
    scale = scales[int(np.argmin(losses))]
    controls = {"linear": model, "physical": Physical(scale)}
    out = HERE / "results"
    (out / "controls.json").write_text(
        json.dumps(
            dict(
                weights=model.head.weight.detach().tolist(),
                scales=scales,
                source_validation_losses=losses,
                chosen_scale=scale,
            ),
            indent=2,
        )
        + "\n"
    )
    with (out / "control_paths.jsonl").open("w") as f:
        for d in (3, 4, 5):
            cube = Cube("3" * d)
            geometry = MovePatches(cube)
            tails = perimeter(cube)
            for k in (4, 6, 8):
                for state, word in suites[d, k]:
                    row = dict(
                        dimension=d,
                        walk_length=k,
                        start=color_string(state),
                        scramble=" ".join(encode_move(cube.moves[a]) for a in word),
                        methods={},
                    )
                    for name, net in controls.items():
                        policy = PatchPolicy(net, geometry, True)
                        plain, _, n = beam(cube, state, policy, "control", tails, k + 2)
                        row["methods"][name] = pack(cube, state, plain, n)
                    f.write(json.dumps(row) + "\n")
                f.flush()


if __name__ == "__main__":
    main()
