"""Choose prefix length penalties on the predefined development set and record the exact inputs."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "assessment"))
from human_judge import load, score


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    torch.set_num_threads(1)
    protocol = json.loads((HERE / "protocol.json").read_text())
    candidates = {(c, g) for c in protocol["compactness_grid"] for g in protocol["stage_grid"]}
    dev = ROOT / protocol["development_manifest"]
    expected = {json.loads(row)["id"] for row in dev.read_text().splitlines()}
    assert len(expected) == 24
    judge_file = ROOT / "assessment/results/style_judge.pt"
    judge = load(judge_file)
    summary = {}
    settings = {}
    inputs = [HERE / "protocol.json", dev, judge_file]
    for model in ("graph", "tree"):
        path = HERE / f"development_{model}.jsonl"
        inputs.append(path)
        measurements = defaultdict(dict)
        for line in path.read_text().splitlines():
            row = json.loads(line)
            pair = (row["compactness"], row["stage_weight"])
            assert pair in candidates and row["id"] not in measurements[pair] and row["verified"]
            likelihood = score(judge, row["scramble_moves"], row["moves"])
            measurements[pair][row["id"]] = (likelihood, len(row["moves"]))
        assert set(measurements) == candidates and all(set(group) == expected for group in measurements.values())
        means = {pair: np.mean(list(group.values()), axis=0) for pair, group in measurements.items()}
        best = min(means, key=lambda p: (-means[p][0], means[p][1], p[1], p[0]))
        settings[model] = dict(compactness=best[0], stage_weight=best[1])
        summary[model] = [dict(compactness=c, stage_weight=g, mean_logp=float(m[0]), mean_htm=float(m[1]))
                          for (c, g), m in sorted(means.items())]
    settings["self"] = settings["graph"]
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in inputs}
    payload = dict(settings=settings, development_starts=len(expected), grid_results=summary, sha256=hashes)
    (HERE / "frozen.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
