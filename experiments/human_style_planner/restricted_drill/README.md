# Full-cube solving with restricted commands

This experiment asks which legal first command begins a shortest solution when the allowed commands vary by instance. The puzzle is a complete 3×3×3 cube scrambled with two adjacent faces, U and R. Its adjacent faces can be renamed by rotating the cube. Both directions of each quarter turn always remain legal. The four grammars respectively allow neither half turn as one command, just U2, just R2, or both. For example, R2 still takes two R commands when R2 is unavailable. The grammar describes a two-face finger-trick drill. Applying the results to individual finger speeds or regrips would require measured ergonomic data.

## GPU experiments and full solutions

The four-rotation move-tree graph chose a shortest first command on 79.13% of 12,600 test decisions. The six-piece graph trained on 293,544 decisions produced 7,317 shortest full solutions on 7,800 harder cases under two attempts per method. The experiment directory includes the live solver, classical and neural comparisons, and every returned move sequence. [Results and reproduction instructions](performance/README.md)

## Solve a scramble

From the human-style planner directory, run the shipped graph checkpoint on a scramble in ordinary U/R notation.

```sh
python restricted_drill/solve.py "R U R' U2 R' U R U R2 U2" --grammar u-half
python restricted_drill/solve.py "R2" --grammar quarter
```

The grammar applies to returned solution commands. Use `quarter` for quarter turns only, `u-half` or `r-half` to allow one face's half turn, or `both` to allow both. The JSON gives the full solution string, its command count, the verification result and the method that produced it. The CLI uses the validation-selected graph hybrid and reconstructs its four-command endgame on demand. For a beam miss it retrieves an exact shortest path from the reverse search table or extends that table with an admissible iterative-deepening search bounded by the inverse input scramble. Deep fallback queries can take longer. A beam solution outside the exact table reports `shortest: null` unless an independent optimality certificate is available. `already_solved` and `exact_endgame` identify direct zero- and short-distance cases.

## Data and reference solutions

A board is represented by the positions and orientations of five active corners and six active edges. Each type has one additional active piece, recoverable from its unoccupied slot and cube orientation constraints. The remaining pieces never move. Reverse breadth-first search gives exact distances and all optimal first moves on the resulting full-board state graph. A separate breadth-first search on 54 stickers confirmed 4,897 shallow distances and 1,692 complete optimal action sets across the four grammars. Every generated reference sequence solved all 54 stickers and respected its legal command set.

For example, validation board 12013301707095109 starts at `U' R U' R U' R U R2 U R' U`. The unrestricted shortest solution is `U' R U' R2 U' R' U R' U R' U` (11 commands). With quarter turns only, a shortest full solution is `U' R U' R R U' R' U R' U R' U` (12 commands).

The four versions of a physical board always travel together. Before training, `protocol.json` specified the seed, depth strata, split and selection metric. All splits use boards of unrestricted command depth 7–11 that also lie within 13 commands under each alternative grammar. The unrestricted depth-seven stratum contained 4,360 boards and was split in the prespecified proportions. The other four strata met their requested sizes. There were 19,386 training boards (77,544 labeled grammar instances), 2,423 validation boards (9,692 instances), and 3,150 untouched test boards (12,600 instances). These are depth-stratified samples from a finite two-face neighborhood. Generalization to arbitrary six-face scrambles remains untested. The exact full-board search oracle is available for this drill and wins whenever its precomputed table is allowed; every predictive model below is evaluated without its full-board key, search depth or table.

## Matched information and models

Each model receives two exact component pattern distances (all active corners and all active edges separately), grammar-specific first-command legality, and the same information for every allowed second command. Immediate inverse turns are omitted. Two-turn lookahead therefore uses 12, 20 or 30 legal terminal nodes for four, five or six allowed first turns. Each step costs one. All methods fixed or selected hyperparameters on validation. Both tables are admissible because solving the full cube requires solving both components.

- The tuned classical score backs up the minimum child estimate and combines it with the first-command lower bound and a component-distance tie break. Five feature weights, five root weights and three temperatures were tested.
- A conditional logistic ranker fits 25 handcrafted summaries of these same root and continuation distances to all 77,544 labeled training instances. Both L2 penalties were validation-tested.
- A histogram gradient-boosted tree receives raw first and continuation distances, legality (missing sentinel), first-command identity and all 25 handcrafted summaries. It is trained on all legal candidate commands over the same 77,544 instances with probability targets uniformly distributed across shortest commands. Two leaf limits, two iteration counts and four calibration temperatures were validation-tested.
- A flattened multilayer perceptron receives the whole tree in its fixed ordering. The action-shared multilayer perceptron applies a shared scorer to each first command and its full ordered continuation array. Widths 24, 48 and 80 were tested for the shared model. We registered width 80 before opening the test panel to give the shared model a parameter count comparable to the widest graph model.
- The graph network embeds proposed first commands and their legal continuations. Child messages are summarized by a mean and maximum and update each physical parent. A second layer sends updated parent information back to children before repeating the update. We tested width 16 with one layer, and widths 24 and 48 with two. The routing control uses the same model and six nonzero cyclic shifts (one per move column, with one repeated shift) to move children to different first-command parents while preserving the total graph size and column identities. Candidate degrees can change. All neural models retain the same fixed classical two-turn residual, including the routing control.

Each neural configuration used AdamW, 11 epochs of all 77,544 instances, the same seed, uniform target mass over all shortest commands, and cross-entropy checkpoint selection. The primary test result uses the first declared seed, 931. A separate fixed-width replication uses two additional independent training seeds and the same 11-epoch budget. The width-48 graph uses 29,041 trainable parameters, the width-80 action-shared MLP uses 30,721 and the full-tree MLP uses 22,278. All relevant widths, counts, validation curves and checkpoints are in `results/`. The Apple Metal GPU trained graph models locally.

## Sealed first-command results

| Model | Correct / 12,600 | Accuracy | Graph gain in percentage points, paired 95% interval |
|---|---:|---:|---:|
| Correctly routed graph | 7,589 | 60.23% | — |
| Action-shared multilayer perceptron | 7,421 | 58.90% | +1.33 [0.65, 1.99] |
| Histogram gradient-boosted trees | 7,399 | 58.72% | +1.51 [0.75, 2.27] |
| Flattened multilayer perceptron | 7,394 | 58.68% | +1.55 [0.70, 2.42] |
| Conditional logistic ranker | 7,159 | 56.82% | +3.41 [2.62, 4.23] |
| Rewired graph | 7,148 | 56.73% | +3.50 [2.63, 4.38] |
| Tuned classical component search | 6,655 | 52.82% | +7.41 [6.33, 8.51] |

At fixed capacity and full training budget, the independent initializations gave graph and action-shared multilayer perceptron accuracies of 60.41%/59.02% (seed 1927) and 60.33%/58.94% (seed 3127). Both paired 95% intervals favored the graph, with differences of 1.40 [0.76, 2.02] and 1.39 [0.75, 2.05] percentage points.

Across the three seeds, graph accuracy averaged 60.33% (between-seed standard deviation 0.09 percentage points), the shared model averaged 58.95% (0.06) and the rewired graph averaged 56.90% (0.18). The difference averaged across seeds was +1.37 points [0.85, 1.89] over shared and +3.42 [2.66, 4.19] over rewired, resampling boards. An equal-logit three-model ensemble scored 60.75% graph, 58.96% shared and 56.98% rewired. Ensemble gains were +1.79 [1.16, 2.40] and +3.78 [2.95, 4.62] points, respectively. The primary result remains the predeclared single seed.

The graph achieved 63.56%, 60.22%, 60.29% and 56.86% respectively under the four grammars. Switching from six commands to quarter turns alone increased the shortest path length on 3,012 of 3,150 boards, from a mean of 9.06 to 11.33 commands. On 830 boards, none of the unrestricted optimal first commands remained optimal with quarter turns only.

The stricter symmetry sensitivity retained 1,651 boards with no training or validation equivalent under a face swap, reversal of both quarter-turn senses, or both. On this harder subset the graph scored 49.92%, the shared multilayer perceptron 48.85%, the boosted tree 47.99% and the rewired graph 46.80%. Graph gains were +1.08 points [0.09, 2.05] over shared, +1.94 [0.77, 3.11] over boosted and +3.12 [1.80, 4.46] over rewired. The interval for graph over flat included zero. A separate check removed 142 test boards whose exact two-turn feature array for any grammar occurred in training or validation. The graph still chose correctly on 7,197/12,032 decisions, compared with 7,034 for the shared model and 7,008 for the boosted tree.

The original width-eight policy-only beam assigned path priority by cumulative negative log move probability. The graph solved **0/256** full cases, the shared model solved **3/256**, the classical score solved **197/256** and the fitted linear ranker **200/256**. Training started at unrestricted depth seven, while a policy rollout visits much shallower boards. The model's first-turn gain did not carry through this deployment. The separate optimal A* check solved all 128 cases with each tie-break policy; graph ordering expanded 53.38 states per case versus classical 52.06 and shared 52.81. The full-state oracle solved all sampled instances optimally and sets the exact ceiling.

## Whole-solve deployment follow-up

After observing the policy-only beam failure, we registered a separate planner protocol in `beam_protocol.json`. The frozen predictors kept all their original weights. Every planner received its own validation-only calibration on the first 64 validation boards and identical four-command exact endgame tables (97, 148, 148, 241 states for the four grammars, respectively). A width-eight beam retained candidates based on their admissible corner/edge bound plus weighted cumulative negative log move probability. We searched three weights and four rules for switching to the classical policy after the first turn or as the bound decreases. The selected graph uses the classical score where one plus the minimum child bound is at most six and a probability weight of 0.75. When another model selects zero weight, its probability still breaks equal-bound ties. The 24-command cap, eight retained candidates, action set, transposition rules and suffix lookup budget are identical.

We assessed the deployment separately on 128 additional boards under all four grammars (512 instances). The previous first-move benchmark included these boards, but their full planner outcomes were unexamined when the follow-up was registered and calibrated. Every stored completed path independently replayed to the fully solved 54-sticker cube.

| Validation-calibrated planner | Completed / 512 | Shortest full solutions / 512 |
|---|---:|---:|
| Graph with near-goal classical policy | 399 | 398 |
| Shared multilayer perceptron | 401 | 396 |
| Histogram gradient-boosted trees | 400 | 395 |
| Classical pattern search | 385 | 381 |
| Full-data linear ranker | 384 | 380 |
| Graph on the first turn only | 383 | 380 |

The graph found a shortest full solution 3.32 percentage points more often than classical pattern search [0.98, 5.86], 3.52 points more often than the fitted linear policy [0.78, 6.45], and 0.39 points more often than the shared multilayer perceptron [−1.37, 2.15]. The graph gain over a boosted tree under the identical validation calibration was 0.59 points [−1.56, 2.54]. Total completed solves favored the shared model by two of 512 and the boosted tree by one. The graph expanded 69.31 nodes per case and the classical baseline 73.44, a paired difference of −4.12 [−7.55, −0.88]. On the 256 original diagnostic cases the repaired graph found 204 solutions, all shortest.

## Reproduction

For Google Cloud, the Vertex AI training launcher selects the education-funded project and runs the graph, shared perceptron and rewired graph on one NVIDIA Tesla T4. The archived job includes CUDA training evidence, model checkpoints and held-out predictions. [Google Cloud training and results](vertex/README.md)

Run from the human-style planner directory with its usual Python dependencies and a C++17 compiler. A complete CPU reproduction can omit the optional Metal device argument. Scoring refuses to open the test panel until each declared validation sweep has a completed result. The saved split contains all complete shortest command sequences, including multiple grammar variants per board.

```sh
python restricted_drill/prepare.py --cache /tmp/restricted-cache
python restricted_drill/audit.py
python restricted_drill/check_solve.py
python restricted_drill/explain_rules.py --cache /tmp/restricted-cache --split validation --index 2
python restricted_drill/train.py --cache /tmp/restricted-cache --classical --models flat shared
python restricted_drill/train.py --cache /tmp/restricted-cache --models graph rewired --device mps
python restricted_drill/boost.py --cache /tmp/restricted-cache
python restricted_drill/evaluate.py --cache /tmp/restricted-cache
python restricted_drill/limitations.py --cache /tmp/restricted-cache
python restricted_drill/symmetry.py --cache /tmp/restricted-cache
python restricted_drill/search_cost.py --cache /tmp/restricted-cache
python restricted_drill/hybrid_plan.py --cache /tmp/restricted-cache
python restricted_drill/boosted_plan.py --cache /tmp/restricted-cache
python restricted_drill/verify_files.py
python restricted_drill/replicate.py --cache /tmp/restricted-cache --models shared
python restricted_drill/replicate.py --cache /tmp/restricted-cache --models graph rewired --device mps
python restricted_drill/replicate.py --cache /tmp/restricted-cache --evaluate
```

`results/test_predictions.npz` stores exact labels, distances and every first-move decision. `results/full_routes.jsonl` stores full scramble strings, optimal full solutions and independently replayed policies on a fixed subset of 64 boards under all four grammars. Beam search uses width 8, maximum depth 24 and cumulative negative log policy probability. All compared policies share the same search and legality checks. A null policy route records failure within budget. Reported first-move confidence intervals are 5,000-draw paired percentile bootstraps clustered by the underlying full board.

The symmetry sensitivity drops every test board related to a training or validation board by swapping the two faces, reversing both quarter-turn senses, or both. Its intervals cluster the remaining symmetry classes. The separate A* check uses the maximum of the two admissible component distances as its primary priority and cumulative negative log policy probability only for ties. A popped goal is an optimal full solution. It compares shared frontier rules, the same 1,600-expansion cap, and the same first 32 shuffled test boards under all four grammars. Expansion counts exclude the final goal pop and are distinct from wall-clock speed.

The repository includes the exact board-grouped training, validation and test splits with all 99,836 optimal reference routes. To train or evaluate without regenerating the data, pass `--cache restricted_drill/dataset`. [Split sizes and generation strata](dataset/strata.json)
