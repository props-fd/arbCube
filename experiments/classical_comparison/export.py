"""Bundle readable complete trajectories from the principal held-out studies and replay all words."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
import zipfile
import numpy as np

HERE = Path(__file__).resolve().parent
STUDIES = {
    "optimal-search": ["optimal/results/compact_paths.jsonl"],
    "timed-full-solves": ["bonds/results/replication_paths.jsonl"],
    "first-timed-confirmation": ["bonds/results/compact_budget_paths.jsonl"],
    "fixed-width-confirmation": ["bonds/results/confirmation_paths.jsonl"],
    "cached-pattern-databases": [
        "pdb/results/cache_confirmation_test.jsonl",
        "pdb/results/frame_stress_test.jsonl",
    ],
    "few-shot-lookahead": ["ranking/results/fewshot_paths.jsonl"],
}


def export(repo):
    sys.path.insert(0, str(repo / "experiments/dimension_transfer/solutions"))
    from puzzle import decode_move, color_string, load_engine, replay

    cube = load_engine(repo / "cubetransfer.zip")("3333")
    counts = {}
    lut = {}

    def decode(word):
        result = []
        for token in word.split():
            if token not in lut:
                lut[token] = decode_move(token, cube)
            result.append(lut[token])
        return result

    with zipfile.ZipFile(HERE / "full-4d-solutions.zip", "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr(
            "README.txt",
            "Each folder is a test cohort. Each text file contains the complete scramble, the 216 initial sticker colors and each successful solver’s entire return sequence. Read from left to right. A token specifies the signed outer face, then the signed directions of rotation. Capital denotes positive, lowercase negative. Each returned path has passed an independent replay. 'Budget exhausted' entries retain failed searches. Consult each study's results for timing, settings and method definitions.\n",
        )
        for group, files in STUDIES.items():
            cases = {}
            for rel in files:
                p = HERE / rel
                for line in p.read_text().splitlines():
                    r = json.loads(line)
                    start = r["start"]
                    case = cases.setdefault(start, dict(scramble=r["scramble"], methods={}))
                    assert case["scramble"] == r["scramble"]
                    if "method" in r:
                        methods = {r["method"]: r["solution"]}
                    elif "methods" in r:
                        methods = r["methods"]
                    elif "paths" in r:
                        methods = r["paths"]
                    else:
                        methods = {
                            k: v for k, v in r.items() if isinstance(v, dict) and "solution" in v
                        }
                    for name, item in methods.items():
                        word = item["solution"] if isinstance(item, dict) else item
                        assert name not in case["methods"] or case["methods"][name] == word
                        case["methods"][name] = word
            verified = failed = 0
            for number, (start, case) in enumerate(cases.items(), 1):
                scrambled = replay(cube, cube.solved, decode(case["scramble"]))
                assert color_string(scrambled) == start
                info = [
                    f"4D puzzle {number}",
                    "",
                    "Scramble from solved",
                    case["scramble"],
                    "",
                    "Starting sticker colors",
                    start,
                ]
                for name, word in case["methods"].items():
                    if word is None:
                        failed += 1
                    else:
                        assert np.array_equal(replay(cube, scrambled, decode(word)), cube.solved)
                        verified += 1
                    info += ["", name, word if word is not None else "Budget exhausted"]
                z.writestr(f"{group}/case-{number:04}.txt", "\n".join(info) + "\n")
            counts[group] = dict(cases=len(cases), verified_paths=verified, failed_runs=failed)
        z.writestr("verification.json", json.dumps(counts, indent=2) + "\n")
    with zipfile.ZipFile(HERE / "full-4d-solutions.zip") as z:
        assert z.testzip() is None
    (HERE / "verification.json").write_text(json.dumps(counts, indent=2) + "\n")
    print(counts)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=HERE.parents[1])
    export(p.parse_args().repo.resolve())
