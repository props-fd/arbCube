# arbCube: which graph connections help a Rubik's Cube coach?

CS224W project. Given a 3×3 competition scramble, a graph-guided planner returns the starting grip, named stages and every turn through to a solved cube, in a style learned from 10,089 replay-verified human solves by 418 people.

- [Full report (PDF)](experiments/human_style_planner/report/report.pdf) · [source](experiments/human_style_planner/report/report.md)
- [Short report (PDF)](experiments/human_style_planner/report/summary.pdf)
- [Illustrated article (HTML)](experiments/human_style_planner/report/report.html)
- [Executed PyTorch Geometric tutorial](experiments/human_style_planner/tutorial.ipynb)

All code, data, trained models, results and reproduction instructions are in [`experiments/human_style_planner/`](experiments/human_style_planner/README.md). Commands in that guide run from that directory.

## Quick start

Python 3.10+ and Node.js 18+.

```sh
cd experiments/human_style_planner
python -m venv .venv
. .venv/bin/activate
python -m pip install -r solver/requirements.txt
python search_extension/solve.py "L2 D' B' U' R' F2 B' R D2 F U2 F2 R2 D L2 D' B" --short-cross
```

Install `requirements.txt` in the same directory for the full experiment toolchain.
