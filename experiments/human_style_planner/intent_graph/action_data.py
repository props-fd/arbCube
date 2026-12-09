"""Supervise a goal-conditioned action policy with every physical turn of annotated insertions."""

import argparse
from pathlib import Path
import numpy as np
from features import cube, cg, fixed, turned_pose, piece_codes, SLOT_SPINS
from dataset import examples


def extract(path):
    ds = {
        k: []
        for k in ["state", "target", "grip", "split", "id", "stage", "step", "slot"]
    }
    # Reuse the exact label filter for the held-out decision task, then independently replay each prefix.
    previous = None
    for row, stage, cross, lo, now, obs, _, _, _, target in examples():
        if obs != 0:
            continue
        if previous != row["id"]:
            route = [cg.apply(cg.GOAL, row["scramble_moves"])]
            for a in row["actions"]:
                route.append(route[-1][cg.PERMS[a]])
            previous = row["id"]
        end = np.flatnonzero(np.array(row["stages"]) == stage)[-1] + 1
        physical = [t for t in range(lo, end) if row["actions"][t] < 18]
        _, colors = cube.ALIGN[cross]
        for slot in range(4) if row["split_id"] in (1, 2) else [target]:
            q = SLOT_SPINS[slot]
            color_map = np.argsort(cg.GOAL[q][4::9])[colors]
            # Condition each transition on the observations available at the previous physical turn,
            # marginalizing intermediate grip changes by converting the next face action to that frame.
            for step, t in enumerate(physical):
                if row["split_id"] in (1, 2) and step >= 2:
                    break
                prev = lo if step == 0 else physical[step - 1] + 1
                grip = color_map[route[prev][4::9]]
                acting = color_map[route[t][4::9]]
                m = row["actions"][t]
                canonical = int(acting[m // 3]) * 3 + m % 3
                ce = piece_codes(turned_pose(fixed(route[prev]), cross, q))
                if row["split_id"] in (1, 2) and step == 0:
                    assert len(grip) == 6
                ds["state"].append(ce[0] * 24 + ce[1])
                ds["grip"].append(grip)
                ds["target"].append(canonical)
                ds["slot"].append(slot)
                for k, v in [
                    ("id", row["id"]),
                    ("stage", stage),
                    ("step", step),
                    ("split", row["split_id"]),
                ]:
                    ds[k].append(v)
    packed = {k: np.asarray(v) for k, v in ds.items()}
    print(
        "Physical goal-conditioned training transitions",
        sum(packed["split"] == 0),
        flush=True,
    )
    np.savez_compressed(path, **packed)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    extract(p.parse_args().out)
