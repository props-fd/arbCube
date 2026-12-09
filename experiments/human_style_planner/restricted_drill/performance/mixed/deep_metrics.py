"""Gather exactly paired graph/hand gains on each measured panel depth stratum."""

from pathlib import Path
import argparse, json
from sensitivity import group_intervals
import numpy as np


def summarize(source, gpath, hpath):
    s = np.load(source)
    yy = s["y"].reshape(-1, 6)
    n = len(yy)
    depth = s["d"][:, 3]
    gs = np.load(gpath).reshape(n, 6)
    hs = np.load(hpath).reshape(n, 6)
    gh = yy[np.arange(n), gs.argmax(1)].reshape(-1, 4)
    hh = yy[np.arange(n), hs.argmax(1)].reshape(-1, 4)
    ans = {}
    nboards = len(gh)
    for d in [None, *sorted(set(depth.tolist()))]:
        m = np.ones(nboards, dtype=bool) if d is None else depth == d
        a = gh[m].mean(1)
        b = hh[m].mean(1)
        ans["all" if d is None else str(d)] = {
            "n": int(m.sum()),
            "graph": float(a.mean()),
            "classical": float(b.mean()),
            "paired_pp": group_intervals(a - b, np.arange(len(a))),
        }
    return ans


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument("graph")
    p.add_argument("hand")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    a.out.write_text(json.dumps(summarize(a.source, a.graph, a.hand), indent=2))
