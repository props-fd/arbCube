"""Check reconstructed CFOP stage ends against a single consistent cross color per solve."""

import argparse
import collections
import gzip
import json
from pathlib import Path
import numpy as np
from build_human import cf, corner, edge, pairs
from cube_graph import PERMS


def scores(root):
    with np.load(root / "human_states.npz") as ds:
        board = ds["state"]
        actions = ds["move"]
    rows = list(map(json.loads, gzip.open(root / "human_trajectories.jsonl.gz", "rt")))
    offset = 0
    observations = collections.defaultdict(collections.Counter)
    for r in rows:
        # Use highest-credit source annotations only and drop stages absent from this trajectory.
        stages = np.asarray(r["stages"])
        direct = np.array(r["stage_origin"]) == 0
        valid = []
        end = []
        for stage in range(7):
            ix = np.flatnonzero(stages == stage)
            if not len(ix) or not direct[ix[-1]]:
                continue
            valid.append(stage)
            end.append(offset + ix[-1])
        offset += len(stages)
        if not end:
            continue
        state = np.take_along_axis(board[end], PERMS[actions[end]], axis=1)
        cent = state[:, 4::9]
        correct = state == np.repeat(cent, 9, axis=1)
        ce = correct[:, np.array(edge)].all(2)
        cc = correct[:, np.array(corner)].all(2)
        cross = ce[:, cf].sum(2)
        f2 = (ce[:, pairs[:, :, 1]] & cc[:, pairs[:, :, 0]]).sum(2)
        opp = np.roll(correct.reshape(-1, 6, 9).all(2), 3, axis=1)
        order = np.argsort(cent, axis=1)
        all_solved = correct.all(1)
        checks = []
        for j, stage in enumerate(valid):
            faceorder = order[j]
            x = cross[j, faceorder] == 4
            f = f2[j, faceorder]
            ll = opp[j, faceorder]
            checks.append(
                (
                    x
                    if stage == 0
                    else x & (f >= stage)
                    if stage < 5
                    else x & (f == 4) & ll
                    if stage == 5
                    else np.repeat(all_solved[j], 6)
                )
            )
        flags = np.stack(checks)
        base = np.argmax(flags.sum(0))
        for s, ok in zip(valid, flags[:, base]):
            for split in [r["split"], "all"]:
                observations[split][f"stage_{s}_total"] += 1
                observations[split][f"stage_{s}_valid"] += int(ok)
    result = {k: dict(v) for k, v in observations.items()}
    (root / "stage_boundary_audit.json").write_text(json.dumps(result, indent=2))
    print(result["test"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    scores(p.parse_args().root)
