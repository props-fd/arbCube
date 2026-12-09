"""Build fixed-frame human decision tensors from complete reconstructed solves."""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"assessment"))
from human_judge import canonical
from trajectory import BOARD, rollout


def prepare(path):
    keys = ("states","hist","moves","split","person","solve","position")
    parts = {k:[] for k in keys}
    people = {}
    with gzip.open(ROOT/"data/human_trajectories.jsonl.gz","rt") as stream:
        for row in map(json.loads,stream):
            if row["split_id"] not in (0,1,2) or any(a>=18 for a in row["scramble_moves"]):
                continue
            moves = np.asarray(canonical(row["actions"]),dtype=np.uint8)
            boards = rollout(row["scramble_moves"],moves)
            if not len(moves) or not np.array_equal(boards[-1],BOARD.goal_color):
                raise ValueError(f"Invalid canonical solution {row['id']}")
            hist = np.full((len(moves),2),27,dtype=np.uint8)
            for j in (1,2):
                hist[j:,-j] = moves[:-j]
            person = people.setdefault(row["athlete"],len(people))
            values=(boards[:-1].astype(np.uint8),hist,moves,np.full(len(moves),row["split_id"],np.uint8),
                    np.full(len(moves),person,np.int32),np.full(len(moves),row["row_id"],np.int32),
                    np.arange(len(moves),dtype=np.uint16))
            for k,v in zip(keys,values):
                parts[k].append(v)
    data = {k:np.concatenate(v) for k,v in parts.items()}
    groups=[set(data["person"][data["split"]==s]) for s in (0,1,2)]
    assert not (groups[0]&groups[1] or groups[0]&groups[2] or groups[1]&groups[2])
    np.savez_compressed(path,**data)
    print("Canonical action counts",np.bincount(data["split"]).tolist(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    prepare(p.parse_args().out)

