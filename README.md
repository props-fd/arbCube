# How to Cheat at the Rubik's Cube World Championship

**GNNs for finding fast, humanlike solves in real time.** Stanford CS 224W (Machine Learning with Graphs) course project by Zachary Ewing, Bennett McAulay and Peter Mugaba Noertoft.

Optimal solvers such as Kociemba's algorithm and DeepCubeA return solutions no person could plan in 15 seconds of inspection. Given a World Cube Association competition scramble, our planner returns at most eight named CFOP stages (cross, four corner–edge pairs, last layer) that solve the cube, read like an expert human solve, and arrive in under 2 seconds on a laptop CPU. It solved all 240 official scrambles we tested.

**Final report:** [How to Cheat at the Rubik's Cube World Championship (Word)](report/How_to_Cheat_at_the_Rubiks_Cube_World_Championship.docx)

All code, data, trained models, results and solution sequences are in [`experiments/human_style_planner/`](experiments/human_style_planner/README.md). Run the commands below from that directory.

## Where each part of the report lives

| Report section | Code, results and instructions |
|---|---|
| Datasets: 10,089 human solve reconstructions from 418 people and the PyG `InMemoryDataset` | [Data and loader](experiments/human_style_planner/data/README.md) |
| Datasets: two-face drills with exact labels | [Drill generation and split audit](experiments/human_style_planner/restricted_drill/performance/data/README.md) |
| Model 1: Four-Macro Move-Tree GNN and route training | [Move-tree policies and matched comparisons](experiments/human_style_planner/restricted_drill/performance/route_policy/README.md) |
| Model 2: Six-Piece Pattern-Distance GNN | [Pattern-distance models](experiments/human_style_planner/restricted_drill/performance/mixed/README.md) · [All drill results](experiments/human_style_planner/restricted_drill/performance/README.md) |
| Model 3: sticker R-GCN ablations, architecture comparison and GNNExplainer | [Model experiments](experiments/human_style_planner/model/README.md) |
| Model 3: Corner–Edge Pair GNN and human move prediction | [Pair GNN](experiments/human_style_planner/model/cubie_policy.py) · [Ten-action temporal policy](experiments/human_style_planner/temporal_policy/README.md) · [Piece tracking](experiments/human_style_planner/piece_tracks/README.md) · [Boosted-tree baseline](experiments/human_style_planner/history_tree/README.md) |
| Generating full solve plans on 240 WCA scrambles | [Full-plan ranking](experiments/human_style_planner/plan_ranking/README.md) · [Stage search](experiments/human_style_planner/temporal_planner/README.md) · [Benchmark](experiments/human_style_planner/extension_benchmark/README.md) |
| Style judge, Kociemba and DeepCubeA comparisons | [Assessment](experiments/human_style_planner/assessment/README.md) |

Figure 7 of the final report is drawn by [`report/physical_pairs_tall_figure.py`](experiments/human_style_planner/report/physical_pairs_tall_figure.py), and Figure 8 by [`report/stage_accuracy_figure.py`](experiments/human_style_planner/report/stage_accuracy_figure.py) from `action_effect/results/metrics.json`.

Also included: the [preliminary report (PDF)](experiments/human_style_planner/report/report.pdf), its [short version](experiments/human_style_planner/report/summary.pdf) and an [executed PyTorch Geometric tutorial](experiments/human_style_planner/tutorial.ipynb).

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
