"""Rank all candidate target pairs from an observed competition solve or another annotated trajectory."""

import argparse
import json
from pathlib import Path
import numpy as np
import torch

from features import (
    HERE,
    cg,
    cube,
    fixed,
    turned_pose,
    piece_codes,
    SLOT_SPINS,
    historical_points,
    pair_distances,
    macro_graph,
)
from fit import TriggerChoice, data_arrays
from goal_policy import GoalPolicy


def predict(scramble, actions, stage_start, cross, weights):
    if not 0 <= stage_start <= len(actions):
        raise ValueError("Stage boundary must be within the observed solve prefix.")
    route = [cg.apply(cg.GOAL, scramble)]
    for move in actions:
        route.append(route[-1][cg.PERMS[move]])
    physical = [i for i in range(stage_start, len(actions)) if actions[i] < 18]
    if len(physical) not in (0, 2):
        raise ValueError(
            "Provide the boundary state or the first two observed face turns of an insertion."
        )
    mask = np.asarray(
        [[not b for b in cube.facts(fixed(route[stage_start]), cross)[1]]]
    )
    if not mask.any():
        return []
    times = (
        historical_points(actions, stage_start)
        + [stage_start]
        + ([i + 1 for i in physical] if physical else [stage_start] * 2)
    )
    grip = route[-1][4::9]
    g = macro_graph()
    norm = cube.ALIGN[cross][1]
    ds = pair_distances()[0]
    histories = []
    raw = []
    roles = []
    for spin in SLOT_SPINS:
        cemap = np.array(
            [piece_codes(turned_pose(fixed(route[t]), cross, spin)) for t in times]
        )
        histories.append(cemap @ np.array([24, 1]))
        palette = np.argsort(cg.GOAL[spin][4::9])[norm]
        roles.append(palette)
        path = cemap[-3:]
        raw.append(
            [
                *path.ravel(),
                *palette[grip],
                *(ds[c, e] for c, e in path),
                *(np.diff(path, axis=0) != 0).ravel(),
            ]
        )
    if physical and len(actions) != physical[-1] + 1:
        raise ValueError(
            "Terminate the observation immediately following the second physical turn."
        )
    if not physical and len(actions) != stage_start:
        raise ValueError("At the boundary use the prefix ending at that boundary.")
    options = json.loads((weights / "summary.json").read_text())["retained"]["graph"]
    models = []
    x = data_arrays(
        np.array(histories)[None, :, :], np.asarray(raw)[None, :, :], mask, g
    )
    with torch.no_grad():
        for n in options["members"]:
            ck = torch.load(
                weights / (n + ".pt"), map_location="cpu", weights_only=True
            )
            net = TriggerChoice(*ck["config"], g)
            net.load_state_dict(ck["weights"])
            models.append(net.eval()(*x).softmax(1))
        prior = torch.stack(models).mean(0)[0].numpy()
        if physical:
            factors = np.array(options["inverse_action_weights"]["graph"]["weights"])
            logp = factors[0] * np.log(prior.clip(1e-20))
            models = []
            for file in sorted(weights.glob("action_graph_*.pt")):
                ck = torch.load(file, map_location="cpu", weights_only=True)
                model = GoalPolicy("graph", 20, 0.12, g)
                model.load_state_dict(ck["weights"])
                models.append(model.eval())
            for k, t in enumerate(physical):
                prev = stage_start if k == 0 else physical[0] + 1
                ce = torch.tensor([h[k + 3] for h in histories])
                grips = torch.tensor(
                    np.stack([p[route[prev][4::9]] for p in roles])
                ).long()
                scores = torch.stack(
                    [m(ce, grips, torch.arange(4)).softmax(1) for m in models]
                ).mean(0)
                move = actions[t]
                labels = [
                    3 * int(p[route[t][4::9]][move // 3]) + move % 3 for p in roles
                ]
                logp += factors[k + 1] * torch.log(scores[np.arange(4), labels]).numpy()
            prior = np.where(mask[0], np.exp(logp - np.max(logp[mask[0]])), 0)
            prior /= prior.sum()
    return [
        dict(
            slot=int(j), pair=cube.pairname(int(j), cross), probability=float(prior[j])
        )
        for j in np.argsort(-prior)
        if mask[0, j]
    ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scramble", required=True)
    p.add_argument(
        "--prefix",
        default="",
        help="Observed face turns and x/y/z rotations in the held frame.",
    )
    p.add_argument(
        "--start",
        type=int,
        required=True,
        help="Number of tokens completed at start of the insertion.",
    )
    p.add_argument("--cross", choices=list(cube.FACES), required=True)
    p.add_argument("--weights", type=Path, default=HERE / "results")
    a = p.parse_args()
    torch.set_num_threads(1)
    actions = [cg.LABELS.index(s) for s in a.prefix.split()]
    print(
        json.dumps(
            predict(cube.parse(a.scramble), actions, a.start, a.cross, a.weights),
            indent=2,
        )
    )
