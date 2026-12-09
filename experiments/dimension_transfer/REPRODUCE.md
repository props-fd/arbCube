# Run the full-puzzle solver and experiments

All puzzles in this study have side length three. Dimension counts the independent coordinate axes. A solved state has every sticker on its original face. The neural solver needs NumPy and CPU PyTorch. Matplotlib redraws the figures. The recorded environment was Python 3.10.20, NumPy 2.2.6, PyTorch 2.12.0 and Matplotlib 3.10.9. The simulator and original pretrained checkpoint are loaded from the repository’s `cubetransfer.zip`; the archive SHA-256 is `5bb89a55cfcc1133c61c997a8b1f2d197657c38f4cc08b3b7414174706f683bf`. The three new patch checkpoints are included under `patches/results/`.

## Solve from a scramble or from stickers

From the arbCube repository root, run this 5D example in an environment with NumPy and PyTorch.

```sh
python experiments/dimension_transfer/solutions/solve.py --dimension 5 --method patch \
  --scramble 'aDE ABC CAd aBD dBC bAE CAE bAc'
```

The complete return sequence is `bAe bCE CAe dBc aBd CAD aDe ABc`. You can replace `--scramble` with `--state` followed by a sticker string from any case record. The search receives only that state. The output gives the method, all moves in order, length, replay outcome, and any turns supplied by an exact finishing table. An empty scramble gives the solved state.

Three letters specify a turn: the first picks a signed face and the last two give the signed directions from and toward which the plane turns. Uppercase denotes positive and lowercase negative. In 3D, taking +A = R, +B = U and +C = F yields the Singmaster sequences also printed in the ZIP. The example corpus can be read without installing anything.

- `--method patch` uses the seed-zero active-axis graph model trained on 3D; `--method gnn` uses the archived whole-cube model. Both use beam width four. Adjust the depth cap with `--max-moves`. The default is 12.
- `--finish-turns 2` lets a learned search attach an exact two-turn finish from a small reverse lookup. Its turns count toward the cap. The default is zero.
- `--method constructive` runs Don Hatch’s state-only reference solver. With a JDK installed, run `python experiments/dimension_transfer/constructive/setup.py` once to download the public Java source, verify its pinned digest and compile it into an ignored cache. The Python adapter verifies the returned moves in arbCube. The recorded deep solutions already appear in the archive.
- `--method auto` tries the archived GNN, then the patch GNN, then the installed constructive solver. The output identifies the method that finished.

## Replay the evidence

The following commands assume the repository root and a shell with Bash. Training and evaluation scripts write the corresponding outputs under their local `results/` directories. To reproduce while preserving the delivered evidence, make a separate copy of the experiment directory and pass the original simulator archive with `--archive`. Regenerating the long classical trajectories requires a JDK. The verification of the distributed paths uses only the simulator and NumPy.

```sh
archive="$PWD/cubetransfer.zip"
study=experiments/dimension_transfer
python "$study/solutions/search.py" --archive "$archive"
python "$study/patches/patch.py" --archive "$archive"
python "$study/patches/controls.py" --archive "$archive"
python "$study/patches/confirm.py" --archive "$archive"
python "$study/constructive/setup.py"
python "$study/constructive/deep.py" --archive "$archive"
python "$study/refinement/refine.py" --archive "$archive"
python "$study/summarize.py"
python "$study/verify_and_export.py" --archive "$archive"
python "$study/solution_pdf.py" --archive "$archive"
python "$study/report_pdf.py"
```

The ZIP exporter also reads the shipped exact-distance, adaptation and refinement records. It replays the original scramble, decodes each successful return word and verifies whole-puzzle solvedness by forward sticker permutation. Failures keep their own records. The final command typesets the report using Pandoc and XeLaTeX. To regenerate the additional studies, use their documented commands. The adaptation run uses the earlier transfer audit cases to exclude prior endpoints. [Transfer audit cases](../transfer_audit/results/narrow/cases.jsonl) · [Exact subspace comparison](subspace/README.md) · [Optimal-action measurements](geometry/README.md) · [Adaptation and weight controls](adaptation/README.md) · [Deep solution refinement](refinement/README.md)

## Evidence map

| Location | What it contains |
|---|---|
| `solutions/results/paths.jsonl` | Scramble, state, full path or failure for the archived GNN and sticker-count search, with and without exact finishing |
| `patches/results/patch_paths.jsonl` | Complete paths for both input conventions and three 3D training seeds |
| `patches/results/control_paths.jsonl` | Source-trained linear and physical-score controls on the same test starts |
| `patches/results/confirmation_paths.jsonl` | 96 fresh 5D starts plus the patch model’s deep stress test |
| `constructive/results/deep_paths.jsonl` | Every state and full classical solution on the 20- and 80-turn starts |
| `refinement/results/paths.jsonl.gz` | Complete before-and-after deep solutions and the individual candidate rewrites |
| `subspace/results/cases.jsonl` | Optimal-distance-matched 4D starts, axis witnesses and all returned sequences |
| `adaptation/results/paths_ranks.jsonl` | Search paths and classification rankings at all 54 model/seed/budget combinations |
| `geometry/results/` | Secondary first-move diagnostics with exact sets of shortest-path actions |
