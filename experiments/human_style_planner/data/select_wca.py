import argparse
import hashlib
import json
import gzip
import zipfile
import random
from pathlib import Path
from cube_graph import GOAL, apply, statekey, LABELS


def choose(export, previous, out):
    banned = {
        statekey(apply(GOAL, r["scramble_moves"]))
        for r in map(json.loads, gzip.open(previous, "rt"))
    }
    pools = [[], []]
    rng = random.Random(44607)
    with zipfile.ZipFile(export) as z, z.open("WCA_export_scrambles.tsv") as f:
        next(f)
        for line in f:
            if b"\t333\t" not in line:
                continue
            s, i, comp, event, group, extra, typ, n = (
                line.rstrip(b"\r\n").decode().split("\t")
            )
            if extra != "0" or event != "333":
                continue
            pools[
                int.from_bytes(hashlib.sha256(comp.encode()).digest()[:2], "big") % 5
                == 0
            ].append((s, i, comp, group, typ, n))
    for source, count, fname in [
        (1, 240, "wca_benchmark.jsonl"),
        (0, 6500, "wca_pretraining.jsonl"),
    ]:
        rows = pools[source]
        rng.shuffle(rows)
        seencomp = set()
        accepted = []
        for s, i, comp, group, typ, n in rows:
            if len(accepted) >= count:
                break
            if comp in seencomp and source:
                continue
            try:
                moves = [LABELS.index(v) for v in s.split()]
                assert all(v < 18 for v in moves)
            except (AssertionError, ValueError):
                continue
            key = statekey(apply(GOAL, moves))
            if key in banned:
                continue
            seencomp.add(comp)
            banned.add(key)
            accepted.append(
                dict(
                    id="wca-" + i,
                    competition_id=comp,
                    round_type_id=typ,
                    group_id=group,
                    scramble_num=n,
                    scramble=s,
                    scramble_moves=moves,
                )
            )
        assert len(accepted) == count
        (out / fname).write_text("".join(json.dumps(r) + "\n" for r in accepted))
        print(fname, len(accepted), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("wca")
    p.add_argument("previous")
    p.add_argument("out", type=Path)
    a = p.parse_args()
    choose(a.wca, a.previous, a.out)
