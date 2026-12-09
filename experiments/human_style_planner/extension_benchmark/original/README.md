# Matched comparison on the original 240 official starts

This re-evaluation uses every scramble in the unchanged original WCA test manifest. We preserve the original training, validation, evaluator and 240-scramble test splits. The revised predictors used only the earlier training fold and selected their checkpoints by validation loss. The primary new graph and rewired control use the released beam width of three, move weight eight, stage weight two and remaining-work weight 0.2. The feature-matched tree is reported at both the historical tree setting (stage weight zero) and the graph setting (stage weight two).

A separate cube implementation replays the displayed instructions and original-frame face turns. Named stage endpoints are verified. For the primary canonical style metric, adjacent same-face turns merge even when printed at the boundary between two instructions, matching judge training. For sensitivity, the emitted score evaluates the printed turns without cross-boundary merging, reproducing the historical paper metric. Higher log probability per turn means that the independent evaluator assigns more probability to the selected solution. It does not directly measure human ability to execute it. The half-turn metric is shown for both entirely emitted and merged sequences. We compute paired differences and 95% bootstrap intervals over the 240 unique competition starts, conditional on fixed fits. Additional diagnostics use a common initial sample and are distinguished from validation-only choices in the report.

The per-method trajectories and [full per-scramble scores](per_solve.csv) allow direct inspection. The [summary](summary.json) contains every arm. Each run stores a checksum of its complete path file. The scorer can reuse prior audited rows if input, source code, judge, manifest and table checksums still match. Removing `verified_files.json` forces all trajectories to replay again. The [selected comparisons](key_comparisons.csv) consistently report experimental model minus control. In the [all-pairs comparisons](paired.csv), a row labeled A minus B reports A’s metric minus B’s metric. Fewer turns and higher log probability are favorable.

From the project root:

```sh
python extension_benchmark/original/archive_baselines.py
python extension_benchmark/run.py --original cubie_graph cubie_rewired
python extension_benchmark/run.py --original cubie_graph_ensemble cubie_rewired_ensemble
python extension_benchmark/run.py --original cubie_tree_g0 cubie_tree_g2
python extension_benchmark/score.py --original
python extension_benchmark/original/key_comparisons.py
```

The original human-style score is the arithmetic mean of 240 per-solve mean log probabilities. Each completion has the same weight even when one solver emits more turns. The independent implementation compares all the printed actions after accounting for grip and checks each reconstructed stage goal. Some search extensions explore a longer plan to increase average predicted probability; compare move counts alongside the likelihood column.

For the extended-budget sensitivity, validation selected the starting checkpoint in both the graph and rewired arm. All 28 state-dictionary tensors in each case match exactly, so their paths and scores under fixed search are identical to those already listed. [Tensor equality check](extra_budget.json)

The archive script copies matching legal trajectories from the existing release without rerunning or modifying its models. Normalized-search and lookahead treatments in `search_extension/original` use separate development-selected settings and are included in the joint scorer when available.
