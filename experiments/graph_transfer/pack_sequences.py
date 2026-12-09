"""Bundle each graph experiment's full scramble, state and independently replayed solutions."""

import argparse
import json
import sys
import tempfile
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
PATCH = "Patch GNN trained on the true 3D grid, varied only at inference"
CONTROL = "Patch model retrained in 3D for each layout"
ENCODER = "Frozen cubie encoder with readout fitted to target examples"
DYNAMICS = "Sticker-copy dynamics and planning"

ENCODER_NAMES = {
    "source": "3D-trained encoder, true graph",
    "source_rewired": "3D-trained encoder, rewired graph",
    "random": "Random encoder, true graph",
    "random_rewired": "Random encoder, rewired graph",
    "source_cycled": "3D-trained encoder, relation maps cycled",
    "random_cycled": "Random encoder, relation maps cycled",
    "geometry": "Physical changes alone",
    "raw": "Original cubie attributes",
}

README = """arbCube | Full graph-transfer solutions

Each case file lists a scramble from the solved cube, its resulting sticker
state, and the complete verified solutions found from that state. UNSOLVED
records a search failure. REJECTED records a sequence that reached a goal
under a learned dynamics model but failed on independent true-cube replay.

Read all moves left to right. In a token XYZ, select the signed outer
layer X and rotate it 90 degrees in the plane taking direction Y toward Z.
Capital letters mean positive directions, lowercase letters negative. For
example, aBC selects the negative A face and rotates +B toward +C. To repeat
a test, apply its scramble to solved and then one complete solution. Whole-
puzzle success means every sticker returns to its original facet.

Main/4D and Main/5D contain the shared six-turn scrambles. Source/3D contains
the held-out 3D reference. Confirmation contains fresh encoder test cases.
Each attempted method appears once per tested case. Different methods may
recover the same move sequence.

The frozen cubie encoder study fitted move readouts on 1,024 target states
per seed; the pretrained encoder received only 3D training. The patch study
trained its learned parameters only in 3D. Its controls change the graph at
inference, or explicitly retrain the 3D patch model under a changed layout.
Routing learns one-step sticker-copy dynamics from 3D transitions and supplies
the resulting move permutations to a bounded planner. For all three studies,
the solver receives the test sticker state; the stored scramble is for replay.
"""


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def patch_name(code):
    if code.startswith("matched_"):
        _, layout, seed = code.split("_")
        return f"Degree-matched rewire {int(layout) + 2}, source seed {seed}"
    name, seed = code.split("_")
    label = {
        "grid": "Physical grid",
        "self": "Self messages",
        "rewired": "Degree-matched rewire 1",
    }[name]
    return f"{label}, source seed {seed}"


def export(study, archive):
    sys.path.insert(0, str(study.resolve() / "solutions"))
    from puzzle import color_string, decode_move, load_engine, replay

    Cube = load_engine(archive)
    cubes = {d: Cube("3" * d) for d in (3, 4, 5)}
    cases, states, attempts = {}, {}, defaultdict(dict)
    forward = {}

    # Parsers also accept equivalent signed-axis formulations used by external solvers.
    def tokens(d, word):
        ids = []
        for name in word.split():
            if (d, name) not in forward:
                forward[d, name] = decode_move(name, cubes[d])
            ids.append(forward[d, name])
        return ids

    def register(suite, row):
        d = row["dimension"]
        key = suite, d, row["case"]
        if key in cases:
            assert all(cases[key][k] == row[k] for k in ("start", "scramble"))
            return key
        seq = tokens(d, row["scramble"])
        if "walk_length" in row:
            assert len(seq) == row["walk_length"]
        state = replay(cubes[d], cubes[d].solved, seq)
        assert color_string(state) == row["start"]
        states[key] = state
        cases[key] = row
        return key

    def add(suite, row, group, name, trial):
        key = register(suite, row)
        assert (group, name) not in attempts[key], (key, group, name)
        word = trial["solution"]
        model_word = trial.get("model_word")
        d = row["dimension"]
        if word is not None:
            moves = tokens(d, word)
            assert trial.get("length", len(moves)) == len(moves)
            assert cubes[d].is_solved(replay(cubes[d], states[key], moves))
            assert model_word is None or word == model_word
            status = "VERIFIED"
        elif model_word is not None:
            assert not cubes[d].is_solved(
                replay(cubes[d], states[key], tokens(d, model_word))
            )
            status = "REJECTED"
        else:
            status = "UNSOLVED"
        attempts[key][group, name] = (status, word)

    for row in read(HERE / "cases.jsonl"):
        register("Main", row)
    for row in read(HERE / "interventions/results/source_cases.jsonl"):
        register("Source", row)

    for d in (3, 4, 5):
        suite = "Source" if d == 3 else "Main"
        for stem in (
            f"{d}d",
            f"{d}d_rewires",
            f"{d}d_rewires_seed1",
            f"{d}d_rewires_seed2",
        ):
            rows = read(HERE / f"interventions/results/{stem}.jsonl")
            assert len(rows) == 128
            for row in rows:
                for code, method in row["methods"].items():
                    add(suite, row, PATCH, patch_name(code), method)
        for layout in ("self", "rewired"):
            for seed in range(3):
                rows = read(HERE / f"controls/results/{d}d_{layout}_{seed}.jsonl")
                assert len(rows) == 128
                for row in rows:
                    name = f"{'Self messages' if layout == 'self' else 'Rewired graph'}, source seed {seed}"
                    add(suite, row, CONTROL, name, row)

    for d in (4, 5):
        for seed in (281, 367):
            for stem in ("paths", "relation"):
                for row in read(HERE / f"encoder/results/{stem}_{d}d_seed{seed}.jsonl"):
                    name = f"{ENCODER_NAMES[row['mode']]}, target seed {seed}"
                    add("Main", row, ENCODER, name, row)
    dynamics_names = {
        "trained_0": "3D-trained attention, within candidate blocks",
        "analytic": "Known analytic turn formula",
        "self": "Identity dynamics",
        "opposite": "3D-trained attention, opposite turn labels",
    }
    for row in read(HERE / "routing/results/paths.jsonl"):
        for mode, trial in row["methods"].items():
            add("Main", row, DYNAMICS, dynamics_names[mode], trial)
    for row in read(HERE / "routing/results/whole_layer_paths.jsonl"):
        add("Main", row, DYNAMICS, "3D-trained attention, whole turned layer", row)

    for row in read(HERE / "encoder/results/replication_cases.jsonl"):
        register("Confirmation", row)
    for seed in (281, 367):
        rows = read(HERE / f"encoder/results/replication_paths_5d_seed{seed}.jsonl")
        assert len(rows) == 6 * 128
        for row in rows:
            name = f"{ENCODER_NAMES[row['mode']]}, target seed {seed}"
            add("Confirmation", row, ENCODER, name, row)

    assert Counter((s, d) for s, d, case in cases) == {
        ("Main", 4): 128,
        ("Main", 5): 128,
        ("Source", 3): 128,
        ("Confirmation", 5): 128,
    }
    assert len({r["start"] for r in cases.values()}) == len(cases)
    for suite, d, case in cases:
        expected = {PATCH: 30, CONTROL: 6}
        if suite == "Main":
            expected.update({ENCODER: 16, DYNAMICS: 5})
        elif suite == "Confirmation":
            expected = {ENCODER: 12}
        assert Counter(group for group, name in attempts[suite, d, case]) == expected

    count = Counter()
    by_group = defaultdict(Counter)
    destination = HERE / "graph-solution-sequences.zip"
    with tempfile.TemporaryDirectory(dir=HERE) as tmp:
        output = Path(tmp) / destination.name
        with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as bundle:
            bundle.writestr("README.txt", README)
            for key, original in sorted(cases.items()):
                suite, d, case = key
                lines = [
                    f"{suite} | {d}D | puzzle {case:03}",
                    "",
                    "Scramble, from solved",
                    original["scramble"],
                    "",
                    "Starting sticker state",
                    original["start"],
                ]
                methods = attempts[key]
                for group in (DYNAMICS, ENCODER, PATCH, CONTROL):
                    trials = sorted(
                        (name, result)
                        for (g, name), result in methods.items()
                        if g == group
                    )
                    if not trials:
                        continue
                    lines += ["", group, "-" * len(group)]
                    for name, (status, word) in trials:
                        count[status] += 1
                        by_group[(suite, d)][status] += 1
                        if status == "VERIFIED":
                            lines += [
                                f"{name} | {len(word.split())} moves, replay verified",
                                word,
                            ]
                        elif status == "REJECTED":
                            lines.append(f"{name} | REJECTED by true-cube replay")
                        else:
                            lines.append(f"{name} | UNSOLVED within search budget")
                bundle.writestr(
                    f"{suite}/{d}D/case-{case:03}.txt", "\n".join(lines) + "\n"
                )
            solved_cases = Counter(
                (suite, d)
                for (suite, d, case), trials in attempts.items()
                if any(status == "VERIFIED" for status, _ in trials.values())
            )
            summary = {
                "cases": len(cases),
                "cases_with_a_verified_solution": sum(solved_cases.values()),
                "solved_cases_by_suite": {
                    f"{s}/{d}D": n for (s, d), n in solved_cases.items()
                },
                "attempts": sum(count.values()),
                "outcomes": dict(count),
                "by_suite": {f"{s}/{d}D": dict(c) for (s, d), c in by_group.items()},
            }
            content = json.dumps(summary, indent=2) + "\n"
            bundle.writestr("verification.json", content)
        with zipfile.ZipFile(output) as bundle:
            assert bundle.testzip() is None
            assert len(bundle.namelist()) == len(cases) + 2
        output.replace(destination)
    (HERE / "sequence-verification.json").write_text(content)
    print(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    args = parser.parse_args()
    export(args.study, args.archive)
