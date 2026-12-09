"""Paired per-puzzle contrasts, depth breakdowns, and path verification."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def paired(a, b, depth):
    diff = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    rng = np.random.default_rng(1835107)
    strata = [diff[depth == d] for d in np.unique(depth)]
    boot = sum(rng.choice(z, (20000, len(z)), replace=True).sum(1) for z in strata) / len(diff)
    return dict(
        left=float(np.mean(a)),
        right=float(np.mean(b)),
        difference=float(diff.mean()),
        ci95=np.quantile(boot, [0.025, 0.975]).tolist(),
    )


def summary(repo):
    sys.path.insert(0, str(repo / "experiments/dimension_transfer/solutions"))
    from puzzle import load_engine, decode_move, replay, color_string

    cube = load_engine(repo / "cubetransfer.zip")("3333")
    d = np.load(RES / "fewshot.npz")
    comparisons = {}
    for fold in ("test", "fresh"):
        sel = d["split"] == fold
        by = d["depth"][sel]
        cells = {}
        for n in (48, 192):
            g = np.mean([d[f"3d_{n}_{seed}"][sel] for seed in (6029, 2149)], 0)
            s = np.mean([d[f"scratch_{n}_{seed}"][sel] for seed in (6029, 2149)], 0)
            p = d["pdb"][sel]
            cells[n] = dict(
                vs_pdb=paired(g, p, by),
                vs_scratch=paired(g, s, by),
                depths={
                    str(depth): dict(
                        gnn=float(g[by == depth].mean()),
                        scratch=float(s[by == depth].mean()),
                        pdb=float(p[by == depth].mean()),
                    )
                    for depth in np.unique(by)
                },
            )
        comparisons[fold] = cells
    files = ["full_paths", "full_paths_frontier", "classical_paths", "fewshot_paths"]
    totals = {}
    checks = 0
    records = {}
    for stem in files:
        rows = [json.loads(line) for line in (RES / f"{stem}.jsonl").read_text().splitlines()]
        values = {}
        for i, r in enumerate(rows):
            init = replay(cube, cube.solved, [decode_move(a, cube) for a in r["scramble"].split()])
            assert color_string(init) == r["start"]
            for k, obj in r["paths"].items():
                path = obj.get("solution") if isinstance(obj, dict) else obj
                outcome = path is not None
                if outcome:
                    moves = [decode_move(a, cube) for a in path.split()]
                    assert (
                        cube.is_solved(replay(cube, init, moves)) and len(moves) <= r["depth"] + 2
                    )
                    if r.get("cohort", "certified") == "certified":
                        assert len(moves) >= r["depth"]
                    checks += 1
                values.setdefault(k, []).append(int(outcome))
        depths = np.array([r["depth"] for r in rows])
        vals = {k: np.array(a) for k, a in values.items()}
        records[stem] = (rows, vals, depths)
        totals[stem] = {
            str(dep): {k: int(a[depths == dep].sum()) for k, a in vals.items()}
            for dep in np.unique(depths)
        }
    rr, vals, depths = records["full_paths_frontier"]
    other, more, _ = records["classical_paths"]
    assert [r["start"] for r in rr] == [r["start"] for r in other]
    contrasts = {}
    for dpth in (6, 7, 9, 11):
        ix = depths == dpth
        contrasts[dpth] = {
            k: paired(vals["search_gnn"][ix], baseline[ix], depths[ix])
            for k, baseline in [
                ("classical_width1", vals["classical_2ply"]),
                ("classical_width2", more["classical_width2"]),
                ("linear_lookahead", vals["linear_lookahead"]),
            ]
        }
    freshrows, fr, dep = records["fewshot_paths"]
    idx = dep == 6
    g = (fr["fewshot_3d_192_6029"] + fr["fewshot_3d_192_2149"]) / 2
    fresh = paired(g[idx], fr["classical"][idx], dep[idx])
    example = next(
        (
            r
            for r in freshrows
            if r["depth"] == 6
            and r["paths"]["classical"] is None
            and r["paths"]["fewshot_3d_192_6029"] is not None
        ),
        None,
    )
    out = dict(
        fewshot_ranking=comparisons,
        full_solution_counts=totals,
        equal_wall_time_checks=contrasts,
        fresh_fewshot_full_solve_depth6=fresh,
        example=example,
        successful_paths_replayed=checks,
    )
    (RES / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    print(checks, "full paths independently verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, default=HERE.parents[2])
    summary(p.parse_args().repo.resolve())
