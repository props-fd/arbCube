"""Run, aggregate, and verify the full-solve benchmark at the expanded data scale."""
import argparse
import gzip
from itertools import product
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from make_solve_cases import COUNT, DATA, HERE, LENGTHS, SIZES, previous_ids
from solve.export_paths import TITLES, write
from solve.full_solve import Beam, Cube, SEEDS, apply_forward, build_goal, digest, rows

WEIGHTS = HERE / "results"
OUT = HERE / "eval_results"
SETTINGS = ((32768, 1), (32768, 4), (131072, 1))
ARMS = ("transfer", "scratch")


def held_out(size):
    """Check that observed benchmark states are unique and absent from every fitting split."""
    cases = list(rows(DATA / f"cases_{size}.jsonl"))
    seen = previous_ids(size)
    with gzip.open(WEIGHTS / f"target_{size}_ids.txt.gz", "rt") as f:
        fit_ids = {line.strip() for line in f}
    assert len(fit_ids) == 32768
    with gzip.open(WEIGHTS / f"target_{size}_n131072_ids.txt.gz", "rt") as f:
        full = [line.strip() for line in f]
    assert len(set(full)) == len(full) == 131072 and set(full[:32768]) == fit_ids
    seen.update(full)
    declared = (DATA / f"test_ids_{size}.txt").read_text().splitlines()
    assert [r["state_sha256"] for r in cases] == declared
    assert len(set(declared)) == len(cases) == len(LENGTHS) * COUNT
    assert not seen.intersection(declared)
    for length in LENGTHS:
        assert [r["case"] for r in cases if r["walk"] == length] == list(range(1, COUNT+1))
    return cases


def outcomes(size, arm):
    cases = held_out(size)
    cube = Cube(size, 4)
    decode = {t: a for a, t in enumerate(cube.tokens)}
    goal = build_goal(cube)
    fits = {}
    for (count, epoch), seed in product(SETTINGS, SEEDS):
        infix = "" if count == 32768 else f"_n{count}"
        checkpoint = WEIGHTS / f"target_{size}_{arm}{infix}_epoch{epoch}_seed{seed}.npz"
        with np.load(checkpoint) as w:
            fits[count, epoch, seed] = dict(w)
    OUT.mkdir(exist_ok=True)
    out = OUT / f"outcomes_{size}_{arm}.jsonl"
    pending = out.with_suffix(".part")
    with pending.open("w") as f:
        for case in cases:
            state = apply_forward(cube, cube.solved, [decode[t] for t in case["scramble"]])
            assert digest(state) == case["state_sha256"]
            assert np.unique(state[state != cube.solved] // 2).size == 4
            assert state.tobytes() not in goal
            cap = case["walk"] + 2
            answers = []
            beam = Beam(cube, goal)
            for (count, epoch, seed), weights in fits.items():
                word, expanded = beam.search(state, weights, cap)
                if word is not None:
                    assert len(word) <= cap and np.array_equal(apply_forward(cube, state, word), cube.solved)
                answers.append(dict(examples=count, epoch=epoch, seed=seed, arm=arm, expanded=expanded,
                                    solution=None if word is None else [cube.tokens[a] for a in word]))
            f.write(json.dumps(dict(**case, outcomes=answers), separators=(",", ":")) + "\n")
    pending.replace(out)
    print("Finished", size, arm, len(cases), flush=True)


def verified_records(size):
    """Join the two methods by case and independently replay every successful path."""
    cases = held_out(size)
    cube = Cube(size, 4)
    decode = {t: i for i, t in enumerate(cube.tokens)}
    answers = [list(rows(OUT / f"outcomes_{size}_{arm}.jsonl")) for arm in ARMS]
    assert all(len(outcomes) == len(cases) for outcomes in answers)
    for idx, case in enumerate(cases):
        state = cube.replay(cube.solved, [decode[t] for t in case["scramble"]])
        assert digest(state) == case["state_sha256"]
        joined = []
        for records, method in zip(answers, ARMS):
            row = records[idx]
            assert all(row[k] == v for k, v in case.items())
            assert [(m["examples"],m["epoch"],m["seed"],m["arm"]) for m in row["outcomes"]] == [
                (count,epoch,seed,method) for (count,epoch), seed in product(SETTINGS, SEEDS)]
            for item in row["outcomes"]:
                if item["solution"] is not None:
                    indices = [decode[t] for t in item["solution"]]
                    assert len(indices) <= case["walk"] + 2
                    assert np.array_equal(cube.replay(state, indices), cube.solved)
                joined.append(item)
        yield dict(**case, outcomes=joined)


def intervals(a):
    return np.quantile(a, [.025,.975]).tolist()


def summarize():
    """Stratify paired-bootstrap samples on both size and generating length."""
    rng = np.random.default_rng(641339)
    nboot = 10000
    generations = rng.integers(3, size=(nboot, 3))
    idx = np.arange(nboot)[:, None]
    cubes = {}
    draws = {}
    out = {"cases": len(SIZES)*len(LENGTHS)*COUNT, "seeds": SEEDS, "settings": [{"examples":n,"epochs":e} for n,e in SETTINGS], "n_bootstrap": nboot,
           "by_size_epoch": [], "by_depth_epoch": [], "by_epoch": [], "equal_update_contrasts_by_size": []}
    with ZipFile(OUT / "full-solutions.zip", "w") as archive:
        write(archive,"README.txt",
              "One file per held-out four-dimensional puzzle. Each file gives the scramble followed "
              "by all 18 outcomes for the two training methods, three training seeds and three training settings. "
              "A successful word restores every sticker to its solved color in a fixed reference frame. "
              "A move A-1/BC+ fixes the layer of axis A with coordinate -1, turning it one positive quarter turn "
              "in the B,C plane from B toward C. The layers run from -(n-1) to n-1 in steps of two.\n")
        for size in SIZES:
            records = list(verified_records(size))
            for length in LENGTHS:
                subset = [r for r in records if r["walk"] == length]
                observed = []
                for r in subset:
                    lookup = {(m["examples"],m["epoch"],m["seed"],m["arm"]): m for m in r["outcomes"]}
                    observed.append([[[lookup[n,e,s,a]["solution"] is not None for a in ARMS]
                                      for s in SEEDS] for n,e in SETTINGS])
                    lines = [f"Four dimensions, side {size}, {length}-turn scramble, case {r['case']}",
                             "", "Scramble", " ".join(r["scramble"]), "", "Sticker state SHA256", r["state_sha256"], ""]
                    for m in r["outcomes"]:
                        lines.extend([f"{TITLES[m['arm']]} | {m['examples']} target examples | epoch {m['epoch']} | seed {m['seed']}",
                                      " ".join(m["solution"]) if m["solution"] is not None else "Search budget exhausted.", ""])
                    write(archive,f"side-{size}/walk-{length:02d}/case-{r['case']:03d}.txt","\n".join(lines))
                values = np.asarray(observed, np.int8)
                assert values.shape == (COUNT,len(SETTINGS),len(SEEDS),len(ARMS))
                ids = rng.integers(COUNT, size=(nboot, COUNT))
                cubes[size,length] = values
                draws[size,length] = values[ids].mean(axis=1)

    def group(keys):
        cases = np.concatenate([cubes[k] for k in keys])
        boot = np.mean([draws[k] for k in keys], axis=0)
        result = []
        for ei, (count, epoch) in enumerate(SETTINGS):
            one = cases[:,ei]
            gap = one[:,:,0]-one[:,:,1]
            delta = boot[:,ei,:,0] - boot[:,ei,:,1]
            result.append({"examples":count, "epoch":epoch, "updates":count*epoch//64, "cases":len(one),"trials_per_method":len(one)*len(SEEDS),
                           "transfer_solved":int(one[:,:,0].sum()),"scratch_solved":int(one[:,:,1].sum()),
                           "transfer_rate":float(one[:,:,0].mean()),"scratch_rate":float(one[:,:,1].mean()),
                           "gain":float(gap.mean()),"paired_ci95":intervals(delta.mean(axis=1)),
                           "case_and_seed_ci95":intervals(delta[idx,generations].mean(axis=1)),
                           "seeds":{s:{"transfer":float(one[:,j,0].mean()),"scratch":float(one[:,j,1].mean())}
                                    for j,s in enumerate(SEEDS)},
                           "transfer_only":int((gap==1).sum()),"scratch_only":int((gap==-1).sum())})
        # The final two settings both receive 2,048 updates in batches of 64.
        observed_change = cases[:,2] - cases[:,1]
        sampled_change = boot[:,2] - boot[:,1]
        changes = {}
        for i,name in enumerate(ARMS):
            v = sampled_change[:,:,i]
            changes[name] = {"difference":float(observed_change[:,:,i].mean()),
                             "paired_ci95":intervals(v.mean(axis=1)),
                             "case_and_seed_ci95":intervals(v[idx,generations].mean(axis=1))}
        paired_gain = sampled_change[:,:,0] - sampled_change[:,:,1]
        changes["difference_of_gains"] = {"difference":float((observed_change[:,:,0]-observed_change[:,:,1]).mean()),
                                         "paired_ci95":intervals(paired_gain.mean(axis=1)),
                                         "case_and_seed_ci95":intervals(paired_gain[idx,generations].mean(axis=1))}
        return result, changes

    for size in SIZES:
        records, change = group([(size,k) for k in LENGTHS])
        out["by_size_epoch"].extend(dict(size=size,**r) for r in records)
        out["equal_update_contrasts_by_size"].append(dict(size=size,**change))
    for length in LENGTHS:
        out["by_depth_epoch"].extend(dict(length=length,**r) for r in group([(s,length) for s in SIZES])[0])
    out["by_epoch"], out["equal_update_contrasts"] = group(list(product(SIZES,LENGTHS)))
    # This descriptive contrast compares independent puzzles across sides using the same seed pairs.
    endpoint = []
    for side in (2, 5):
        observed = np.concatenate([cubes[side, d][:,2] for d in LENGTHS])
        sampled = np.mean([draws[side, d][:,2] for d in LENGTHS], axis=0)
        endpoint.append(((observed[:,:,0] - observed[:,:,1]).mean(), sampled[:,:,0] - sampled[:,:,1]))
    contrast_draws = endpoint[1][1] - endpoint[0][1]
    out["largest_budget_side5_minus_side2_gain"] = {
        "difference": float(endpoint[1][0] - endpoint[0][0]),
        "paired_ci95": intervals(contrast_draws.mean(axis=1)),
        "case_and_seed_ci95": intervals(contrast_draws[idx,generations].mean(axis=1)),
    }
    out["verified_solutions"] = sum(r["transfer_solved"] + r["scratch_solved"] for r in out["by_epoch"])
    out["model_case_trials"] = sum(2*r["trials_per_method"] for r in out["by_epoch"])
    (OUT/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
    print(json.dumps(out["by_epoch"],indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--size", type=int, choices=SIZES)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--summarize", action="store_true")
    args = p.parse_args()
    if args.summarize:
        summarize()
    elif args.size is not None and args.arm is not None:
        outcomes(args.size,args.arm)
    else:
        p.error("Supply --size and --arm, or --summarize.")
