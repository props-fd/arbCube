# Complete four-dimensional solutions after target training

For each side length, this experiment compares the Three-Dimensional Pretrained and Fine-Tuned Graph Neural Network with the Four-Dimensional Trained-from-Scratch Graph Neural Network. Both receive the same four-dimensional training states before evaluation. Every evaluation starts with a scrambled sticker configuration and finishes only when all stickers match the solved coloring in the fixed frame. The solver receives the scrambled colors and the common path-length cap. Every successful move sequence is replayed using forward sticker destinations.

The independent cases are the held-out puzzles. The three seeds are fitted model replicates applied to those same cases. Solved fractions average across the seeds. Paired intervals in the summary resample whole held-out puzzles within scramble-length strata and retain the pairing between methods. A second interval also resamples the three seed pairs. The intervals are pointwise. The measured search budgets use a fixed beam width and a path-length cap; wall-clock speed and optimal path length are outside this comparison. [Predefined protocol](protocol.md)

## Reproduction

Run the following in this directory after building all matched model checkpoints. NumPy, PyTorch and a C++17 compiler are required. Setting the number of linear algebra threads to one can reduce the runtime.

```sh
for n in 2 3 4 5; do python full_solve.py pilot --size "$n"; done
python full_solve.py select
for n in 2 3 4 5; do python full_solve.py test --size "$n"; done
python full_solve.py verify
python summarize.py
python export_paths.py
```

[Complete case files](full-solution-sequences.zip) give a scramble and all eighteen outcomes per test puzzle. The [summary](results/summary.json) includes per-size, per-budget, per-difficulty and per-seed results, paired uncertainty intervals, and size and budget contrasts. The [pilot selection](results/selection.json) records the chosen common scramble lengths and the pooled success rate at every candidate length. The JSONL files retain all generating sequences, fitted seed identifiers, and full solutions. A null solution indicates the search exhausted its budget. Coordinate labels and turn signs are explained inside the archive.

## Target optimizer exposure

After the primary study, we held the four-dimensional training set at 32 examples and trained both arms for 320 optimizer updates. We used the original 768 held-out sticker states again, which allows a paired comparison with the earlier 20-update condition. This exploratory control uses equal update counts to examine the interpretation of the primary label-budget comparison. Its outcomes and intervals are in [the exposure summary](results/exposure_summary.json) and its complete sequences are in [the additional-update archive](additional-update-solutions.zip).

```sh
for n in 2 3 4 5; do python exposure.py --size "$n"; done
python exposure.py --summarize
python export_paths.py --exposure
```
