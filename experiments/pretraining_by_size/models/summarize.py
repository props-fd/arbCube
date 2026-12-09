"""Learning curves and groupwise diagnostics, paired across methods and optimizations."""
import csv
import json

import numpy as np

from train import Cube, independent_walks
from scorer import BUDGETS, RESULTS, SEEDS, load_weights, score


def main():
    rows = []
    for size in (2, 3, 4, 5):
        cube = Cube(size, 4)
        ids = (RESULTS / f"target_{size}_ids.txt").read_text().splitlines()
        hold, labels, regenerated = independent_walks(cube, 256, 120774 + size, ids[:max(BUDGETS)])
        assert ids[max(BUDGETS):] == regenerated and len(set(ids)) == len(ids)
        outer = np.array([abs(m["layer"]) == size-1 for m in cube.moves])
        has_outer, has_inner = labels[:,outer].any(1), labels[:,~outer].any(1)
        groups = {"all": np.ones(len(hold),bool), "outer only": has_outer & ~has_inner,
                  "inner only": has_inner & ~has_outer, "both": has_inner & has_outer}
        raw = json.loads((RESULTS / f"diagnostics_{size}.json").read_text())
        x = cube.features(hold)
        for budget in BUDGETS:
            rates = {}
            for method in ("transfer", "scratch"):
                correct = []
                for seed in SEEDS:
                    logits = score(x, load_weights(size, budget, seed, method))
                    # Different BLAS reductions can break ties in a different order.
                    # Retained outcomes are the fitting framework's deterministic top scores.
                    result = np.array(raw[f"{seed}-{budget}-{method}"]["correct"], dtype=int)
                    assert np.all(np.isfinite(logits))
                    possible = (logits >= logits.max(axis=1, keepdims=True)-1e-4)
                    discrepancy = result != labels[np.arange(len(hold)),logits.argmax(1)]
                    if discrepancy.any():
                        assert np.all((possible & labels).any(1)[discrepancy])
                        assert np.all((possible & ~labels).any(1)[discrepancy])
                    correct.append(result)
                rates[method] = np.array(correct).mean(axis=0)
            for label, keep in groups.items():
                n = int(keep.sum())
                if n == 0:
                    continue
                transferred = rates["transfer"][keep]
                scratch = rates["scratch"][keep]
                delta = transferred - scratch
                rng = np.random.default_rng(15003)
                boot = delta[rng.integers(n, size=(10000,n))].mean(axis=1)
                rows.append({"side":size,"target_examples":budget,"eligible_layer":label,
                             "cases":n,"transfer":float(transferred.mean()),"scratch":float(scratch.mean()),
                             "difference":float(delta.mean()),"lo95":float(np.quantile(boot,0.025)),
                             "hi95":float(np.quantile(boot,0.975))})
    with (RESULTS/"move_accuracy.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
