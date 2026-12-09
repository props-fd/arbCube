# Full-solve planner

From the project directory run `python solver/solve.py "L2 D' B' R2 D F' B2 U2"` for a numbered plan, or add `--json` for machine-readable moves. Python with NumPy and CPU PyTorch plus Node.js 18 or newer are sufficient for the default planner. `kociemba` is needed to reproduce the short-path baseline. The default loads `model/checkpoints/history_graph.pt` with one CPU thread, beam width 3, move-policy weight 8 and stage weight 2. The solved starting state yields zero instructions. `--method rule` runs a rule-based CFOP solver and `--method length` chooses shorter valid macros.

Start holding white up and green front. If the plan specifies an inspection rotation, make it once. Execute the later turns in the new view. Pair labels identify the two side colors in the starting frame. For example, the labels U and R refer to white and red. The JSON field `moves` replays everything in the original fixed frame, with IDs 0–17 spanning URFDLB times clockwise, half, and counterclockwise. The `notation` within each instruction replays the same physical turns in the displayed hold. The raw trajectory and the displayed instructions both return the cube to a solved orientation.

## Search

A persistent Node process proposes legal CFOP macro moves. At the cross it considers all six cross colors and two different edge orders. At each later search node it proposes solving **each** currently unsolved corner–edge pair, with two upper-layer setups. OLL and PLL phases also consider different setups. It never needs to enumerate the Cartesian product of all stage sequences. The beam prunes physical intermediate positions before the following stage: at most three survive. Every accepted macro is executed on a second Kociemba-order sticker model. A cross must complete all four edges; a pair move must add a slot and restore the cross and previously solved slots at the end. OLL restores F2L and orients the last face; PLL solves the cube. Empty and combined stages are skipped. Standard OLL numbers 1–57 and PLL names are matched from cubie orientations and permutations up to upper-face adjustments. The compiler independently checks the displayed turn sequence after reorienting the cube.

For a partial path, the ordering cost is `HTM + 0.2 * predicted_remaining + beta * (sum_move_surprisal + stage_weight * sum_stage_surprisal)`. The neural model supplies distributions over 27 actions and seven stages. The history model gets the two preceding actions. It evaluates colors and moves in the actual printed orientation and scores the inspection rotation. The stage loss uses the current macro’s verified target stage, separately for each of the four F2L positions. Physical goal tests apply to every method. Whole-path reranking instead scores completed candidates by mean move surprisal plus `0.01 * HTM`. Short candidates come from color-conjugate Kociemba runs and, when supplied, weighted A* with the published DeepCubeA weights. The stronger structured reranker gets six independently completed CFOP solutions, one per cross color.

## Experiments

`benchmark.py` takes an input JSON Lines file and an output filename. Each input must include `id` and `scramble_moves`. Every machine solve stores its fixed-frame moves, named steps when applicable, timing and verification outcome. The case classifier uses the fact tables in `standard_cases.json` extracted from [csTimer's CFOP case definitions](https://github.com/cs0x7f/cstimer/blob/master/src/js/scramble/scramble_333_edit.js). The macro implementations come from [Scott McKenzie's MIT-licensed Rubik's Cube Solver 1.2.0](https://github.com/slammayjammay/rubiks-cube-solver). Its license is included with the bundled JavaScript.

```sh
python solver/benchmark.py assessment/human_development.jsonl solver/results/dev_stage_sweep.jsonl --methods 'guided@8~0,guided@8~0.5,guided@8~2' --guide model/checkpoints/history_graph.pt --threads 1
python solver/select_beta.py solver/results/dev_stage_sweep.jsonl assessment/results/style_judge.pt solver/results/stage_selection.json
python solver/benchmark.py data/wca_benchmark.jsonl solver/results/wca_history_guided.jsonl --methods 'guided_history,flat_history,guided_history_nomacro~0' --guide model/checkpoints/history_graph.pt --flat model/checkpoints/history_self.pt --beta 8 --stage-weight 2 --threads 1
python solver/benchmark.py data/wca_benchmark.jsonl solver/results/wca_history_rerank.jsonl --methods rerank_cfop --tag _history --guide model/checkpoints/history_graph.pt --threads 1
python solver/verify_outputs.py solver/results/wca_history_guided.jsonl
```

The `flat_history` label in the serialized history runs uses the same architecture and number of learned parameters with all neighbor messages replaced by self messages. The `guided_history_nomacro~0` label refers to the same physical-stage beam search with a stage-likelihood coefficient of zero. The `wca_ablations.jsonl` methods `guided` and `flat` correspond respectively to training without symmetry augmentation and training without same-cubie edges. The `timing_s` metric uses a warm process. Reranking adds measured generation time, including unsuccessful and duplicate attempts, when consuming offline DeepCubeA proposals. Recorded regrips are unavailable for generated paths. Physical milestone agreement and ergonomic proxies are evaluated separately in `assessment/`.

## Additional controls and provenance

The Markov search uses the smoothed human-training-fold trigram table stored as the `prior` tensor in `history_graph.pt`. Its scores depend only on the two preceding actions, including any initial rotation. The competitor uses the same candidate macro generator, physical completion tests, beam width and displayed hold as the graph policy. Its estimated remaining cost and stage loss are both zero. Independent tuning on the 24 development scrambles selects its own move-policy weight. The complete results are `results/wca_markov.jsonl` and `results/human_markov.jsonl`.

```sh
python solver/benchmark.py assessment/human_development.jsonl solver/results/dev_markov_sweep.jsonl --methods markov@0,markov@0.5,markov@2,markov@8 --markov --guide model/checkpoints/history_graph.pt --threads 1
python solver/benchmark.py data/wca_benchmark.jsonl solver/results/wca_markov.jsonl --methods markov --markov --beta 8 --guide model/checkpoints/history_graph.pt --threads 1
```

`standard_cases.json` is a numeric extraction of the OLL/PLL tables in csTimer revision `c708af0a4175bf6384bfb6a6a6eb214869a91d62`. The unchanged source lives in `vendor/cstimer_scramble_333.js`. The original project distributes it under GPL-3.0, reproduced in `vendor/CSTIMER-LICENSE`. `python solver/build_case_index.py` regenerates the exact JSON from the bundled source. The reference Sune maps to OLL 27, and a T permutation maps to T-perm. [Pinned csTimer source](https://github.com/cs0x7f/cstimer/blob/c708af0a4175bf6384bfb6a6a6eb214869a91d62/src/js/scramble/scramble_333_edit.js) · [Original GPL-3.0 license](https://github.com/cs0x7f/cstimer/blob/c708af0a4175bf6384bfb6a6a6eb214869a91d62/LICENSE)

The benchmark environment used Python 3.10.20, NumPy 2.2.6, CPU PyTorch 2.12.0 and Node.js 25.9.0. Kociemba used the 1.2.1 Python distribution. `python -m pip install -r solver/requirements.txt` installs the Python dependencies. Node.js must already be installed.

## Boosted-tree diagnostic

`tree_control.py` runs the same six-color physical CFOP proposal engine, beam width, three-headed scoring function, history encoding and replay checks with independently trained boosted trees. The move classifier starts from the same smoothed trigram prior. The additional tree heads predict stage and remaining moves from hand-engineered sticker and cubie features. The learned graph model and the tree control both re-score partial paths between macro stages. `wca_boosted.jsonl` and `human_boosted.jsonl` use the frozen primary settings, beta 8 and stage weight 2. A separate four-setting grid evaluates sensitivity on development starts. The released solver still defaults to the prespecified graph checkpoint.

```sh
python -m pip install 'xgboost==2.1.4'
python solver/tree_control.py assessment/human_development.jsonl solver/results/dev_boosted_sweep.jsonl --grid
python solver/tree_control.py data/wca_benchmark.jsonl solver/results/wca_boosted.jsonl
python solver/tree_control.py assessment/human_benchmark.jsonl solver/results/human_boosted.jsonl
python solver/verify_outputs.py solver/results/wca_boosted.jsonl solver/results/human_boosted.jsonl
```

`wca_long_graph.jsonl` and `human_long_graph.jsonl` hold the longer-budget graph and edge-free comparison with exactly the same beam settings. These are separate training-budget diagnostics. The primary released checkpoint and its selection are documented above.

The tree-specific development selection was beta 8 and stage weight 0. For that diagnostic, run the last two commands with `--stage-weight 0 --label boosted_tuned` and use the filenames `results/wca_boosted_tuned.jsonl` and `results/human_boosted_tuned.jsonl`. The tree checkpoints themselves stay fixed. The report contrasts these results with the identical-settings comparison.
