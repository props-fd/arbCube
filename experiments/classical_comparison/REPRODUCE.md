# Reproduce the 4D comparisons

From the root of the arbCube repository, run the following command in a Python environment with NumPy, CPU PyTorch and a C++17 compiler. The recorded environment used Python 3.10.20, NumPy 2.2.6 and PyTorch 2.12.0. All data and fitted weights needed to run the example are in the checkout. The solver uses the engine and earlier experiment modules already shipped with arbCube. Numeric timing depends on the CPU and its load.

```sh
python experiments/classical_comparison/solve.py --method 3d \
  --scramble 'bCD cAd DBc bAC BAD DAc BAc BAD CAb DAB ABD cAD'
```

The reported move sequence is `cAd ABd CAB DAb BAC BCd DAC BAd bAc DBC cAD bCd`. The command accepts a standalone 216-character `--state` from the corpus in place of a scramble. Choose `--method 4d` for the target-trained compact guide or `--method classical` for the hand-coded guide. The default beam allowance is 250 ms for interactive use. The experiment used `--cpu-ms 15`; input parsing and one-time setup are outside that search deadline. Add `--search optimal --max-moves 8` for depth-capped IDA* on short scrambles. In optimal mode the cap is on the number of turns; the CPU deadline applies to beam mode only. Both modes independently replay a returned solution.

## Experiments and reproduction

Each directory contains code, settings, recorded results and complete scrambles and solutions. Generate the trained contact checkpoints before rerunning the optimal-search study. The overall report uses the existing arbCube report theme for PDF output. All experiments can be run from the organized repository.

- [Contact-graph learning and matched full solves](bonds/README.md) includes the model, same-width comparisons, compact CPU tests and per-case records.
- [Optimal solver integration](optimal/README.md) includes admissible one- and two-piece tables, a three-turn goal perimeter, the independent shortest-path check and repeated timings.
- [Learning a two-ply lookahead](ranking/README.md) compares first moves and full solutions with classical search.
- [Adapting pattern-database weights](pdb/README.md) reports one forward pass per starting puzzle and the additional classical contact baseline.

To replay the released principal cohorts and rebuild the PDF, run the following from the project root. The figure script uses Matplotlib. Typesetting requires Pandoc and XeLaTeX.

```sh
cd experiments/classical_comparison
python export.py
python plot.py
python typeset.py
```

The solution ZIP covers the principal held-out cohorts. Each case gives every turn from the solved puzzle to the starting state and each returned word all the way back to solved. Eligible methods that exhausted their budgets stay in the file. Repeated solvers and seeds can produce the same sequence. [Verified case and path counts](verification.json)
