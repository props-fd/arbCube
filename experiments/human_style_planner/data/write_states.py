"""Serialize complete verified trajectories plus their supervised transition tensors."""

import gzip
import json
import os
from pathlib import Path
import numpy as np
from cube_graph import GOAL, PERMS, apply, solved


def save(rows, out, prefix):
    out = Path(out)
    names = [
        "state",
        "move",
        "stage",
        "remaining",
        "solve_id",
        "split",
        "sub8",
        "action_origin",
        "stage_origin",
    ]
    parts = {k: [] for k in names}
    texts = out / f"{prefix}_trajectories.jsonl.gz"
    with gzip.open(str(texts) + ".part", "wt", encoding="utf8") as f:
        for i, r in enumerate(rows):
            a = np.array(r["actions"], dtype="uint8")
            T = len(a)
            s = apply(GOAL, r["scramble_moves"])
            states = np.empty((T, 54), dtype="uint8")
            for t, m in enumerate(a):
                states[t] = s
                s = s[PERMS[m]]
            if not T or not solved(s):
                raise ValueError((r["id"], "replay"))
            parts["state"].append(states)
            parts["move"].append(a)
            parts["stage"].append(np.array(r["stages"], dtype="uint8"))
            parts["remaining"].append(np.arange(T, 0, -1, dtype="int16"))
            parts["solve_id"].append(np.full(T, i, dtype="int32"))
            parts["split"].append(np.full(T, r["split_id"], dtype="uint8"))
            parts["sub8"].append(np.full(T, r.get("sub8", -1), dtype="int8"))
            parts["action_origin"].append(np.array(r["action_origin"], dtype="uint8"))
            parts["stage_origin"].append(np.array(r["stage_origin"], dtype="uint8"))
            r["row_id"] = i
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    os.replace(str(texts) + ".part", texts)
    np.savez_compressed(
        out / f"{prefix}_states.tmp.npz",
        **{k: np.concatenate(x) for k, x in parts.items()},
    )
    os.replace(out / f"{prefix}_states.tmp.npz", out / f"{prefix}_states.npz")
    print(prefix, len(rows), sum(len(r["actions"]) for r in rows), flush=True)


def encode(tokens):
    from cube_graph import expand

    actions = []
    origins = []
    for m, k in tokens:
        seq = expand(m, k)
        actions.extend(seq)
        origins.extend(
            (int(m in "xyz") if len(seq) == 1 else (3 if a >= 18 else 2)) for a in seq
        )
    return actions, origins
