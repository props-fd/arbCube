"""Time new-table feature extraction separately from the ranker's per-state work."""

import argparse
from time import perf_counter
from pathlib import Path
import json, numpy as np
from bank import HERE, open_bank, features


def main(a):
    start = perf_counter()
    bank = open_bank(a.cache)
    warm = perf_counter() - start
    s = np.load(a.cache / "extra-labels.npz")["s"]
    data = []
    for _ in range(5):
        start = perf_counter()
        x = features(bank, s)
        data.append(perf_counter() - start)
    result = {
        "rows": len(s),
        "pattern_columns": 6,
        "total_table_memory_bytes": 6 * 24**5,
        "uint8_feature_bytes_per_observation": int(x[0].nbytes),
        "ordered_distance_lookups_per_observation": int(x[0].size),
        "open_cached_bank_seconds": warm,
        "batch_seconds_5_repeats": data,
        "median_microseconds_per_state": float(np.median(data)) * 1e6 / len(s),
    }
    (a.out / "feature_timing.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    main(p.parse_args())
