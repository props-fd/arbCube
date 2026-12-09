from pathlib import Path
import argparse
import json
from cube_graph import lex
from write_states import encode, save


def main(inp, out):
    rows = []
    for line in inp.read_text().splitlines():
        r = json.loads(line)
        moves = []
        stages = []
        origin = []
        for stage, group in enumerate(r.pop("groups")):
            m, k = encode(lex(group.replace("PRIME", "'")))
            moves.extend(m)
            origin.extend(k)
            stages.extend([stage] * len(m))
        rows.append(
            dict(
                r,
                actions=moves,
                stages=stages,
                action_origin=origin,
                stage_origin=[3] * len(moves),
                source="Rule-based CFOP solver on World Cube Association scramble",
                split="train",
                split_id=0,
                sub8=-1,
            )
        )
    save(rows, out, "synthetic")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    main(a.input, a.out)
