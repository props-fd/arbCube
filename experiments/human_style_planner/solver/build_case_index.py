"""Extract the standard last-layer names and cubie-coordinate representatives from csTimer."""

import argparse
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent


def table(text, name):
    start = text.index("var " + name + "_map = ")
    block = text[start : text.index("];", start)]
    return [
        [int(a, 16), int(b, 16), label]
        for a, b, label in re.findall(
            r"\[(0x[\da-f]+), (0x[\da-f]+), \d+, '([^']+)'", block
        )
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=HERE / "vendor" / "cstimer_scramble_333.js"
    )
    parser.add_argument("--output", type=Path, default=HERE / "standard_cases.json")
    a = parser.parse_args()
    text = a.source.read_text()
    data = {name: table(text, name) for name in ["oll", "pll"]}
    assert len(data["oll"]) == 58 and len(data["pll"]) == 21
    a.output.write_text(json.dumps(data, separators=(",", ":")) + "\n")
