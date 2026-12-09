"""Train the same physical graph on 6k and 30k synthetic positions at fixed optimizer budget."""

import argparse
from pathlib import Path
from learner import fit, HERE

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results/curve")
    p.add_argument("--device", default="cpu")
    p.add_argument("--counts", nargs="+", type=int, default=[6000, 30000, 199999])
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    for n in a.counts:
        fit(
            argparse.Namespace(
                cache=a.cache,
                out=a.out,
                device=a.device,
                count=n,
                rows_per_epoch=6000,
                modes=["graph", "move_mlp"],
                width=[12],
                epochs=12,
                batch=256,
                seed=606,
            )
        )
