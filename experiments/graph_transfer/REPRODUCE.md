# Run the graph-transfer experiments

The experiment needs the existing arbCube archive and its sibling `experiments/dimension_transfer` code and pretrained checkpoints. The recorded CPU environment used Python 3.10.20, NumPy 2.2.6 and PyTorch 2.12.0. Figure generation uses Matplotlib 3.10.9. The sparse graph demonstration uses PyTorch Geometric 2.7.0. The readable ZIP opens without installing anything. Its 512 case files give the generating moves, sticker state, a complete move sequence or failure for every method attempted on that case, and independent replay status.

## Solve a 5D scramble with the frozen 3D graph encoder

From the arbCube repository root, run:

```sh
study="$PWD/experiments/graph_transfer"
prior="$PWD/experiments/dimension_transfer"
archive="$PWD/cubetransfer.zip"
python "$study/encoder/solve.py" --study "$prior" --archive "$archive" \
  --dimension 5 --scramble 'eCd eAC CBd bDe aDe bDe'
```

The default is the first fit of the pretrained cubie-slot encoder. It returns the full sequence `aDE bDe bDe CBD eAc eCD`. Use `--state` with a sticker string from the ZIP instead of `--scramble` to start directly from the observed colors. The JSON output identifies the seed, mode and result. [Saved fitted heads, full trial data and training protocol](encoder/README.md)

## Reproduce the results

The following commands assume the same shell variables defined above. For quick verification of the released trials, run `pack_sequences.py` from the study directory first. It rebuilds the ZIP by independently replaying all successful words. The ZIP includes verified results for 9,598 of the 20,736 method trials, covering 412 distinct starts. Multiple methods may find the same word. Failed budgeted searches and simulator-rejected proposals keep separate statuses.

```sh
cd "$study"
python make_cases.py
python encoder/transfer.py --study "$prior" --archive "$archive"
python encoder/relation.py --study "$prior" --archive "$archive"
python encoder/summarize.py --include-relation
python encoder/replicate.py --study "$prior" --archive "$archive"
python encoder/plot.py
python routing/run.py
python routing/unmasked.py
python routing/figure.py
python pyg/check.py --study "$prior" --archive "$archive"
python pack_sequences.py --study "$prior" --archive "$archive"
python typeset.py
```

Regenerate the face-grid studies by running the procedures in the intervention and retraining guides before the final ZIP export. The prior study supplies the 3D source fitting code and graph weights. Commands write outputs into each study’s results folder. The PDF export additionally requires Pandoc and XeLaTeX. [Inference interventions and all eight rewires](interventions/README.md) · [Matched retraining](controls/README.md) · [Copy-graph source and controls](routing/README.md) · [PyTorch Geometric equivalence check](pyg/README.md)

## Evidence map

| Folder or file | Evidence |
|---|---|
| `cases.jsonl` | 128 common whole-puzzle 4D starts and 128 common 5D starts |
| `encoder/results` | Original and confirmation outcomes, training and test identities, fitted heads and paired comparisons |
| `interventions/results` | Frozen 3D patch GNN on true, self-only and rewired graphs |
| `controls/results` | Equal-parameter models retrained on 3D for each graph choice |
| `routing/results` | Learned move-edge weights, exhaustive action audits, full planner outputs and rejected words |
| `pyg/results/check.json` | Sparse–dense attention errors and independently checked sticker senders |
| `sequence-verification.json` | Per-suite replayed path and failure counts from the exported ZIP |
