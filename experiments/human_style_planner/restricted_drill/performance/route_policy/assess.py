"""Summarize endpoint and first-action performance with paired physical-board bootstrap intervals."""

from pathlib import Path
import argparse, json
import numpy as np


def main(root):
    data = {}
    for panel in ["test", "confirmation"]:
        dd = {p.stem: np.load(p) for p in sorted((root / panel).glob("*.npz"))}
        base = dd["graph"]
        metrics = {}
        for k, z in dd.items():
            assert np.array_equal(z["board"], base["board"]) and np.array_equal(
                z["d"], base["d"]
            )
            metrics[k] = {
                "solved": (z["length"] >= 0).astype(float),
                "shortest": (z["length"] == z["d"]).astype(float),
            }
            if "first" in z:
                metrics[k]["first"] = z["first"].astype(float)
        results = {}
        for subset, mask in [
            ("all", np.ones(len(base["board"]), bool)),
            ("away_from_original_training_symmetry", base["novel"]),
        ]:
            if not mask.any():
                continue
            table = {}
            n = int(mask.sum())
            rng = np.random.default_rng(90451)
            for metric in ["first", "solved", "shortest"]:
                keys = [k for k in metrics if metric in metrics[k]]
                matrix = np.column_stack(
                    [metrics[k][metric][mask].mean(1) for k in keys]
                )
                deltas = matrix[:, keys.index("graph"), None] - matrix
                samples = np.concatenate(
                    [deltas[rng.integers(n, size=(50, n))].mean(1) for _ in range(100)]
                )
                for j, k in enumerate(keys):
                    row = table.setdefault(k, {})
                    row[metric] = int(metrics[k][metric][mask].sum())
                    row["graph_minus_" + metric + "_pp"] = (
                        100
                        * np.r_[
                            deltas[:, j].mean(),
                            np.quantile(samples[:, j], [0.025, 0.975]),
                        ]
                    ).tolist()
            results[subset] = {"boards": n, "cases": 4 * n, "methods": table}
        data[panel] = results
    (root / "comparison.json").write_text(json.dumps(data, indent=2) + "\n")
    for s, x in data.items():
        print(s, {k: v["shortest"] for k, v in x["all"]["methods"].items()}, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    main(ap.parse_args().root)
