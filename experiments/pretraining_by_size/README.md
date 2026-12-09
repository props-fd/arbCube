# Three-dimensional pretraining for four-dimensional twisty puzzles

This CS224W preliminary report compares two training procedures for the same action-scoring graph neural network at side lengths two through five. One starts from demonstrations and practice on the three-dimensional puzzle and fine-tunes on the four-dimensional puzzle. The other starts four-dimensional training from fresh weights. Both solve the same held-out four-dimensional scrambles under the same search budget.

[Preliminary report (PDF)](cs224w-preliminary-report.pdf) · [Readable report and figures](report.md) · [Larger-data experiments and full sequences](scaled/README.md) · [Low-data solve sequences (ZIP)](solve/full-solution-sequences.zip)

## Guide for the Type 1 rubric

| Rubric item | Evidence in the report and repository |
|---|---|
| Motivation, task and data | The abstract and first two pages define the paired question, source demonstrations, target puzzle and scoring rule. The numeric weights, training digests and source row IDs ship with the study. [Training details](models/README.md) |
| Model design and explanation | Page 3 maps sticker adjacency to action scores and gives two excerpts from executable PyTorch Geometric code. [Graph reference](verify_graph.py) · [Numerical comparison](graph-check.json) |
| Analysis and insights | The results compare low-data training with trials reaching 131,072 target puzzles per side and fixed-update comparisons, across four side lengths and three seeds. [Larger-data results](scaled/eval_results/summary.json) [Counts, paired uncertainty intervals and seed breakdown](solve/results/summary.json) |
| Figures | Figure 1 depicts the paired training paths. Figures 2–4 show the larger-data comparisons, the low-data learning curves, and the effect of prolonged fitting. Vector versions are included in the PDF. |
| Implementation and documentation | The source, verification scripts and complete outputs are organized here for local execution. [Geometry checks](geometry/verification.json) · [Training](models/README.md) · [Search](solve/README.md) |

The repository is the code deliverable for this preliminary report. The original progress report identifies the arbCube team as pmn, ben-mcaulay, and props-fd. A Medium account name was not supplied.

The [additional-update experiment](solve/results/exposure_summary.json) holds the 32 target examples fixed and trains both models for 320 updates. [Complete additional-update sequences](solve/additional-update-solutions.zip)

## Reproduce

[Run the larger-data comparison](scaled/README.md). The commands below reproduce the low-data runs. Rebuild the larger-data figure with `python scaled/draw_scale.py` before regenerating the report.

Run the following from this experiment directory with Python, NumPy, CPU PyTorch and a C++17 compiler. These are sufficient to train and replay the primary results. The source demonstration file is the native arbCube corpus, version 1, available through the repository’s existing dataset loader. The provided checkpoints are sufficient for replay and evaluation.

```sh
python -m geometry.verify --repo ../..
python models/train.py --data ../../data/raw/cfop-v1/dataset/training.0
python models/summarize.py
for side in 2 3 4 5; do python solve/full_solve.py pilot --size "$side"; done
python solve/full_solve.py select
for side in 2 3 4 5; do python solve/full_solve.py test --size "$side"; done
python solve/full_solve.py verify
python solve/summarize.py
python solve/export_paths.py
python models/exposure.py
for side in 2 3 4 5; do python solve/exposure.py --size "$side"; done
python solve/exposure.py --summarize
python solve/export_paths.py --exposure
```

For the independent graph implementation check, install PyTorch Geometric. The report figures and PDF also use Matplotlib, Pandoc and XeLaTeX. The PDF builder loads the existing arbCube typography from the sibling dimension-transfer experiment directory.

```sh
python verify_graph.py --output graph-check.json
python draw_design.py
python draw_results.py
python build_pdf.py
```

Each test puzzle in the ZIP includes its complete generating scramble and the complete solution or recorded failure for every model, seed and budget. To interpret a move such as `C-4/AB+`, hold the axis C coordinate at −4 and turn its layer through a positive quarter-turn in the A–B plane. Layer coordinates ascend in steps of two. The source and target spaces both use a fixed goal orientation. Arbitrary whole-puzzle rotations carry no special shortcut. [Legal move lists and complete solve protocol](solve/README.md)
