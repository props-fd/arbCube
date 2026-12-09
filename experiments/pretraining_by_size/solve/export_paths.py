"""Export one plain-text file per held-out puzzle into a portable ZIP archive."""

import argparse
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
R = HERE / "results"
TITLES = {
    "transfer": "Three-Dimensional Pretrained and Fine-Tuned Graph Neural Network",
    "scratch": "Four-Dimensional Trained-from-Scratch Graph Neural Network",
}


def write(z, name, content):
    z.writestr(ZipInfo(name, (2026, 1, 1, 0, 0, 0)), content, compress_type=ZIP_DEFLATED)


def main(exposure=False):
    suite = "exposure" if exposure else "test"
    out = HERE / ("additional-update-solutions.zip" if exposure else "full-solution-sequences.zip")
    with ZipFile(out, "w") as z:
        write(z, "README.txt",
              "One file per held-out 4D puzzle. Each file gives the scramble in order from the fixed "
              "solved position, then one full solution or failure for each model, target label "
              "budget, and training seed. Solution moves start at the scrambled configuration.\n\n"
              "A token such as A-1/BC+ means rotate the indicated slice with A-coordinate -1 "
              "by a positive quarter-turn in the B,C plane. A positive turn maps old positive B "
              "to positive C and old positive C to negative B. The slice coordinates for side "
              "length n run from -(n-1) through +(n-1) in steps of two. The search verified "
              "every lettered sticker color in the fixed global frame.\n\n"
              "Case files belong to the final test. The separate, disjoint selection pilot is "
              "recorded under solve/results in the repository. Sort order is side length, "
              "generating length, and held-out case number.\n")
        for size in range(2, 6):
            for line in (R / f"{suite}_{size}.jsonl").read_text().splitlines():
                r = json.loads(line)
                title = f'Side length {size}, four dimensions, {r["walk"]}-turn scramble, case {r["case"]}'
                lines = [title, "", 'Scramble', ' '.join(r["scramble"]),
                         "", "Scrambled sticker configuration SHA256", r["state_sha256"], ""]
                for m in r["outcomes"]:
                    label = f'{TITLES[m["arm"]]} | {m["budget"]} four-dimensional training states | seed {m["seed"]}'
                    if exposure:
                        label += " | 320 target updates"
                    answer = m["solution"]
                    lines.extend([label, " ".join(answer) if answer is not None else "Search budget exhausted.", ""])
                name = f'side-{size}/walk-{r["walk"]:02d}/case-{r["case"]:03d}.txt'
                write(z, name, "\n".join(lines))
    print(out, out.stat().st_size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exposure", action="store_true")
    main(parser.parse_args().exposure)
