"""Predict the intended F2L pair from a scramble, its solve prefix and one observed turn."""

import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
from scipy.special import softmax
import torch

HERE = Path(__file__).resolve().parent


class Recognizer:
    def __init__(self, project, out, tag="graph"):
        sys.path.insert(0, str(project / "intent_graph"))
        from features import macro_graph, pair_distances
        from goal_policy import GoalPolicy

        self.graph = macro_graph()
        self.dist = pair_distances()[0]
        self.opts = json.loads((out / "summary.json").read_text())["selected"][tag]
        self.prior = joblib.load(out / "prior.joblib")
        self.models = []
        for name in self.opts["names"]:
            ck = torch.load(out / (name + ".pt"), map_location="cpu", weights_only=True)
            model = GoalPolicy(ck["family"], ck["width"], ck["drop"], self.graph)
            model.load_state_dict(ck["weights"])
            self.models.append(model.eval())

    @torch.inference_mode()
    def predict(self, scramble, prefix, start, cross):
        from features import (
            cg,
            cube,
            SLOT_SPINS,
            piece_codes,
            turned_pose,
            fixed,
            historical_points,
            observed_features,
        )
        from classical import scores

        if (
            not 0 <= start < len(prefix)
            or sum(m < 18 for m in prefix[start:]) != 1
            or prefix[-1] >= 18
        ):
            raise ValueError(
                "End the prefix at the first physical face turn after the insertion boundary."
            )
        route = [cg.apply(cg.GOAL, scramble)]
        for m in prefix:
            route.append(route[-1][cg.PERMS[m]])
        facts = cube.facts(fixed(route[start]), cross)
        if not facts[0]:
            raise ValueError("The supplied cross must be solved at the boundary.")
        mask = np.asarray([[not b for b in facts[1]]])
        if not mask.any():
            return []
        points = historical_points(prefix, start) + [start] * 3
        hist = []
        raw = []
        grips = []
        actions = []
        for spin in SLOT_SPINS:
            path = np.array(
                [piece_codes(turned_pose(fixed(route[t]), cross, spin)) for t in points]
            )
            hist.append(path @ np.array([24, 1]))
            palette = np.argsort(cg.GOAL[spin][4::9])[cube.ALIGN[cross][1]]
            grip = palette[route[start][4::9]]
            grips.append(grip)
            m = prefix[-1]
            actions.append(3 * int(palette[route[-2][4::9]][m // 3]) + m % 3)
            c, e = path[-1]
            raw.append(
                [*path[-3:].ravel(), *grip, *([int(self.dist[c, e])] * 3), 0, 0, 0, 0]
            )
        hist = np.asarray(hist)[None]
        raw = np.asarray(raw)[None]
        obs, _ = observed_features(hist, raw, mask, self.graph)
        c, e = hist // 24, hist % 24
        x = np.concatenate(
            [raw, hist, c, e, obs]
            + [np.eye(24, dtype=np.uint8)[piece].reshape(1, 4, -1) for piece in [c, e]],
            axis=-1,
        ).astype(np.float32)
        prior = np.maximum(scores(self.prior, x, mask)[0], 1e-12)
        probs = [
            model(
                torch.tensor(hist[0, :, -1]).long(),
                torch.tensor(np.asarray(grips)).long(),
                torch.arange(4),
            ).softmax(1)[torch.arange(4), actions]
            for model in self.models
        ]
        lp = torch.stack(probs).mean(0).log().numpy()
        ranking = softmax(
            np.where(
                mask[0],
                self.opts["prior_scale"] * np.log(prior)
                + self.opts["action_scale"] * lp,
                -1e9,
            )
        )
        return [
            dict(
                slot=int(i),
                pair=cube.pairname(int(i), cross),
                probability=float(ranking[i]),
            )
            for i in np.argsort(-ranking)
            if mask[0, i]
        ]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project", type=Path, default=HERE.parent)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--scramble", required=True)
    p.add_argument("--prefix", required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--cross", choices=list("URFDLB"), required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    recognizer = Recognizer(a.project, a.out)
    from features import cg, cube

    actions = [cg.LABELS.index(x) for x in a.prefix.split()]
    print(
        json.dumps(
            recognizer.predict(cube.parse(a.scramble), actions, a.start, a.cross),
            indent=2,
        )
    )
