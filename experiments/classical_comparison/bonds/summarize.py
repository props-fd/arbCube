"""Paired solve-rate differences for the locked equal-width full-puzzle tests."""

from collections import defaultdict
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    rng = np.random.default_rng(730475)
    out = {}
    for file in ("test", "confirmation"):
        groups = defaultdict(dict)
        for line in (HERE / "results" / f"{file}_paths.jsonl").read_text().splitlines():
            row = json.loads(line)
            groups[row["method"]][(row["walk"], row["case"])] = bool(row["solution"] is not None)
        out[file] = {}
        for m in sorted(groups):
            base = groups["bonds"]
            assert set(base) == set(groups[m])
            x = np.array([int(groups[m][k]) - int(base[k]) for k in sorted(base)]).reshape(3, -1)
            # The design samples the same number of cases at each scramble length.
            ix = rng.integers(x.shape[1], size=(15000, 3, x.shape[1]))
            boot = x[np.arange(3)[None, :, None], ix].mean((1, 2))
            out[file][m] = {
                "solves": sum(groups[m].values()),
                "paired_gain": x.mean(),
                "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
                "only_graph": int((x > 0).sum()),
                "only_rule": int((x < 0).sum()),
            }
    (HERE / "results/paired.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out["confirmation"])


if __name__ == "__main__":
    main()
