"""Independently replay the exported move strings and bundle complete, readable trajectories."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import sys
import textwrap
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "solutions"))
from puzzle import color_string, decode_move, encode_move, load_engine, replay

README = """arbCube — full trajectories

Each case file gives a complete scramble from solved, the resultant sticker state,
and each successful solver's complete move sequence back to solved. The entries
marked UNSOLVED report budget exhaustion. A solver receives the state only.
Files are grouped by dimension and generating walk length; lengths are not
necessarily shortest distances. Lowercase means the negative axis, uppercase the
positive axis. In a token XYZ, select the outer face normal to signed axis X and
turn that layer by 90 degrees so signed direction Y rotates toward signed
direction Z. Example: aBC holds the negative A layer and rotates +B toward +C.
Apply tokens from left to right; line breaks do not interrupt a sequence.

The supplementary 4D folders give exact-distance subgroup tests and adaptation
runs; adaptation entries explicitly identify the number of 4D training samples.
The 3D files additionally give Singmaster sequences, taking +A=R, +B=U and
+C=F. The main-folder GNN policies trained only in 3D. The explicitly marked
Hatch reference is a classical solver; its witnesses may have thousands of turns.
Refinement variants start with that complete constructive solution and shorten
selected windows. The patch and linear refiners were trained in 3D.
The two-turn perimeter, where used, is an exact lookup on the target geometry.
"""


def singmaster(cube, ids):
    result = []
    for k in ids:
        m = cube.moves[k]
        a = m["axis"]
        i, j, t = m["plane"]
        direction = (
            (1 if (i, j, a) in [(0, 1, 2), (1, 2, 0), (2, 0, 1)] else -1) * t * np.sign(m["layer"])
        )
        face = (("L", "R"), ("D", "U"), ("B", "F"))[a][int(m["layer"] > 0)]
        result.append(face if direction < 0 else face + "'")
    return " ".join(result)


def extra_studies(bundle, cube):
    groups = defaultdict(dict)
    for line in (HERE / "subspace/results/cases.jsonl").read_text().splitlines():
        r = json.loads(line)
        name = f"subspace/{r['stratum']}/exact_{r['exact_qtm']}/{r['endpoint_sha256'][:16]}.txt"
        for method, answer in r["solutions"].items():
            groups[name][method] = (
                r["scramble_ids"],
                answer["ids"] if answer is not None else None,
            )
    for line in (HERE / "adaptation/results/paths_ranks.jsonl").read_text().splitlines():
        r = json.loads(line)
        for trial in r["paths"]:
            name = f"adaptation/4D_case_{trial['case']:03}.txt"
            label = f"{r['regime']}, seed {r['seed']}, {r['training_states']} target states"
            groups[name][label] = trial["scramble"], trial["solution"]
    verified = 0

    def words(ids):
        return " ".join(encode_move(cube.moves[i]) for i in ids)

    for name, trials in groups.items():
        original = next(iter(trials.values()))[0]
        start = replay(cube, cube.solved, original)
        lines = [
            "Full 4D puzzle",
            "Scramble:",
            words(original),
            "Starting sticker state:",
            color_string(start),
        ]
        for label, (scramble, ids) in trials.items():
            assert original == scramble
            if ids is not None:
                assert cube.is_solved(replay(cube, start, ids))
                verified += 1
            lines += ["", label, words(ids) if ids is not None else "UNSOLVED at this budget"]
        bundle.writestr(name, "\n".join(lines) + "\n")
    return len(groups), verified


def export(archive):
    Cube = load_engine(archive)
    cubes = {i: Cube("3" * i) for i in (3, 4, 5)}
    # Decode once, including every equivalent sign convention.
    lookup = {}
    for d, cube in cubes.items():
        chars = "aAbBcCdDeE"[: 2 * d]
        lookup[d] = {}
        for a in chars:
            for b in chars:
                for c in chars:
                    if len({a.lower(), b.lower(), c.lower()}) == 3:
                        token = a + b + c
                        lookup[d][token] = decode_move(token, cube)
    records = {}
    for filename, mode in [
        ("solutions/results/paths.jsonl", "archive"),
        ("patches/results/patch_paths.jsonl", "patch"),
        ("patches/results/control_paths.jsonl", "control"),
        ("patches/results/confirmation_paths.jsonl", "confirmation"),
        ("constructive/results/deep_paths.jsonl", "constructive"),
    ]:
        for line in (HERE / filename).read_text().splitlines():
            r = json.loads(line)
            key = r["dimension"], r["start"]
            if key not in records:
                records[key] = dict(
                    dimension=r["dimension"],
                    start=r["start"],
                    scramble=r["scramble"],
                    walk_length=r["walk_length"],
                    methods={},
                )
            case = records[key]
            assert r["scramble"] == case["scramble"]
            if mode == "constructive":
                case["methods"]["Hatch constructive reference"] = r["solution"]
            else:
                for method, result in r["methods"].items():
                    case["methods"][mode + " " + method] = result["solution"]
    labels = {
        "table": "exact lookup",
        "stickers": "sticker agreement",
        "gnn": "3D-trained patch GNN",
        "linear": "3D-trained linear scorer",
    }
    with gzip.open(HERE / "refinement/results/paths.jsonl.gz", "rt") as source:
        for line in source:
            r = json.loads(line)
            case = records[r["dimension"], r["start"]]
            assert case["scramble"] == r["scramble"]
            assert case["methods"]["Hatch constructive reference"] == r["original"]
            for method, result in r["methods"].items():
                label = "Constructive solution with window refinement by " + labels[method]
                case["methods"][label] = result["solution"]
    output = HERE / "examples"
    output.mkdir(exist_ok=True)
    counts = defaultdict(int)
    examples = {}
    verified = 0
    with zipfile.ZipFile(HERE / "full_solution_sequences.zip", "w", zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("README.txt", README)
        for r in records.values():
            d, k = r["dimension"], r["walk_length"]
            cube = cubes[d]
            word = [lookup[d][t] for t in r["scramble"].split()]
            state = replay(cube, cube.solved, word)
            assert color_string(state) == r["start"] and len(word) == k
            count = counts[d, k]
            counts[d, k] += 1
            lines = [
                f"{d}D cube, {k}-turn scramble, case {count + 1}",
                "",
                "Scramble (from solved):",
                textwrap.fill(r["scramble"], 95),
            ]
            if d == 3:
                lines += ["Singmaster: " + singmaster(cube, word)]
            lines += ["", "Starting sticker state:", r["start"]]
            for method, seq in r["methods"].items():
                if seq is None:
                    lines += ["", method + " — UNSOLVED at this budget"]
                    continue
                ids = [lookup[d][t] for t in seq.split()]
                if not cube.is_solved(replay(cube, state, ids)):
                    raise ValueError((d, k, count, method))
                verified += 1
                lines += ["", f"{method} — {len(ids)} turns to solved:", textwrap.fill(seq, 95)]
                if d == 3:
                    lines += ["Singmaster: " + textwrap.fill(singmaster(cube, ids), 95)]
                # Pick a short, uncapped-in-print example; prefer a path different from literal reversal.
                if k in (6, 8) and method in ("archive gnn", "patch axes_0", "patch all_0"):
                    inverse = [int(cube.inv[t]) for t in reversed(word)]
                    priority = (k, ids != inverse, method == "archive gnn", -len(ids))
                    if d not in examples or priority > examples[d][0]:
                        examples[d] = (
                            priority,
                            dict(
                                dimension=d,
                                case=count + 1,
                                depth=k,
                                method=method,
                                scramble=r["scramble"],
                                solution=seq,
                                length=len(ids),
                                start=r["start"],
                            ),
                        )
            content = "\n".join(lines) + "\n"
            bundle.writestr(f"{d}D/walk_{k:02}/case_{count + 1:03}.txt", content)
            if k == 80 and count == 0:
                (output / f"{d}D_80_turn_scramble.txt").write_text(content)
        extra_cases, extra_paths = extra_studies(bundle, cubes[4])
    (output / "short_solutions.json").write_text(
        json.dumps([v[1] for _, v in sorted(examples.items())], indent=2) + "\n"
    )
    print(
        len(records),
        "main endpoints;",
        verified,
        "main full paths;",
        extra_cases,
        "supplementary case files;",
        extra_paths,
        "supplementary paths verified",
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive", type=Path, default=HERE.parents[1] / "cubetransfer.zip")
    export(ap.parse_args().archive)
