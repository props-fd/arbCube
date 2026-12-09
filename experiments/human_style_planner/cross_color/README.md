# Recognizing a speedcuber's intended pair on a new cross color

Given a recorded solve, its cross color, an annotated insertion boundary, and the first physical face turn after that boundary, predict which available corner–edge pair the person is inserting. Every supervised training example has an up-face or down-face cross. The transfer evaluation uses actual front-, back-, left- and right-cross solves by different people. Cross color describes the initial solved color frame. Cubers can hold that color in several orientations during the solve. All models receive coordinates aligned to the cross and hypothesized target, and the person's observed grip.

The training split has 6,668 pair choices and 47,131 goal-labelled turns from 221 athletes. Model selection uses 1,799 up/down choices from 28 other athletes. The evaluation contains 1,208 side-cross decisions from 537 solves by 11 athletes, plus 2,111 up/down decisions by held-out athletes for context. Every retained insertion has at least two unsolved candidate pairs and sufficient physical turns for the archived decision benchmark. Original splits keep both athlete identities and symmetry-normalized scramble keys disjoint. No side-cross observations enter model fitting, hyperparameter selection, or canonical augmentation.

## Method

A shared boosted-tree prior estimates which pair the solver will choose at the boundary, using the observed piece positions, grip and costs under cross-preserving moves. For each candidate, a second model estimates the probability of the single human turn under the hypothesis that the candidate is the target. Combining these scores ranks the candidates. The model knows when the insertion begins. Its inputs stop at the first physical turn. A direct classifier instead predicts the target in one step from the same boundary information, observed turn and resulting piece positions.

The graph describes 576 joint configurations of one oriented corner and its matching edge. Each configuration has 27 legal cross-preserving outgoing moves, grouped by which side or top face acts. Two rounds of typed mean aggregation update configuration embeddings. The action decoder reads both current and successor embeddings. The split changes the physical cross color in the original recording; every decoder sees the same target-relative coordinates, grip and possible moves. The graph hypothesizes that similar configurations share human move preferences.

Two independently seeded configurations use 16 hidden channels with dropout 0.06 or 28 channels with dropout 0.22. The candidate-shared and flat perceptrons have the same decoders across widths and the same dropout sweep. The edge-rewired model preserves the graph's size and degree. Each model trains ten epochs; source validation action loss selects its checkpoint. Source pair-choice loss selects the two-seed ensemble configuration and prior/action calibration. Tree baselines sweep 15 or 31 leaves, and an interpolated empirical policy sweeps five count-smoothing strengths. The direct boosted classifier sees canonically aligned before/after boards, turn identity, distances and the same historical geometry. All neural fits used the local Apple M1 Pro GPU.

## Results

| Predictor | Correct out of 1,208 | Side-cross accuracy | Side-cross log loss | Held-out up/down accuracy | Side-cross accuracy excluding the most frequent athlete |
|---|---:|---:|---:|---:|---:|
| Boundary-only tree prior | 843 | 69.78% | 0.672 | 71.39% | 66.51% |
| Direct boosted choice classifier | 979 | 81.04% | 0.457 | 83.61% | 78.44% |
| Empirical action counts and tree prior | 1,013 | 83.86% | 0.410 | 84.46% | 83.49% |
| Boosted action policy and tree prior | 1,013 | 83.86% | 0.400 | 84.23% | 85.32% |
| Blend of direct and action-policy trees | 1,010 | 83.61% | 0.391 | 85.22% | 83.03% |
| Flat action perceptron and tree prior | 1,020 | 84.44% | 0.402 | 84.27% | 83.94% |
| Candidate-shared action perceptron and tree prior | 1,023 | 84.69% | 0.408 | 83.89% | 85.78% |
| Rewired configuration graph and tree prior | 1,028 | 85.10% | 0.405 | 84.13% | 86.70% |
| Physical configuration graph and tree prior | 1,028 | 85.10% | 0.397 | 84.51% | 85.32% |

One athlete contributed 990 of 1,208 side-cross decisions (82.0%). The remaining ten athletes contributed 218. Available-pair counts were two in 491 stages, three in 348 stages and four in 369 stages. The athlete bootstrap draws entire people with replacement 12,500 times. With 11 people and uneven contributions, the test gives limited population-level precision.

* The difference against the direct boosted choice classifier was +4.06 percentage points (paired 95% athlete interval +1.25 to +10.67).
* The difference against the boosted action policy and tree prior was +1.24 percentage points (paired 95% athlete interval -1.62 to +1.60).
* The difference against the flat action perceptron and tree prior was +0.66 percentage points (paired 95% athlete interval -0.50 to +3.53).
* The difference against the candidate-shared action perceptron and tree prior was +0.41 percentage points (paired 95% athlete interval -2.09 to +2.00).
* The difference against the rewired configuration graph and tree prior was +0.00 percentage points (paired 95% athlete interval -2.61 to +0.28).

The compact physical graph gave the best source-validation choice loss among the graph configurations. Its two individual seeds produced 85.02% and 84.44% after transfer. The size-matched compact rewired graph reached 85.51%. The validation-selected wider rewired ensemble tied the physical graph at 85.10%. The classical blend had lower side-cross log loss than the physical graph. These comparisons support transfer of the goal-conditioned formulation and leave the contribution of physical edges uncertain.

## Reproduction

Run these commands from the human-style planner directory with its Python dependencies. The output checkpoints include a trained recognizer. The GPU sweep accepts either Apple's MPS device or CUDA. CPU is also supported.

```sh
python pair_intent/dataset.py --out /tmp/choices.npz
python intent_graph/features.py --data /tmp/choices.npz --output /tmp/pair-tracks.npy
python intent_graph/action_data.py --out /tmp/goal-actions.npz

common=(--choices /tmp/choices.npz --actions /tmp/goal-actions.npz --tracks /tmp/pair-tracks.npy)
python cross_color/run.py "${common[@]}" --mode base
python cross_color/direct.py "${common[@]}"
python cross_color/run.py "${common[@]}" --mode net --device mps --seeds 51 224
python cross_color/evaluate.py --choices /tmp/choices.npz
python cross_color/verify.py --project . --choices /tmp/choices.npz --actions /tmp/goal-actions.npz --out cross_color/results/verification.json
python cross_color/check_predict.py
```

For a live recorded example, run:

```sh
python cross_color/predict.py --cross B --start 8 --scramble "L2 B2 U' L2 U2 B2 R2 U F' L D' U' L B' L U' F U F2" --prefix "x' z2 U R' F' D' R' D2 y' R'"
```

A separate facelet simulator replays every original side-cross stage, including cube rotations. It recovered all 1,208 observed target labels, the 3,502 available candidates, and all 4,832 canonical first-turn observations when considering each of four targets. Another check exercised the live recognition interface on 48 independently sampled held-out stages, without reading later actions.

[Dataset counts](results/data.json) · [Independent replay](results/verification.json) · [Live example and probability check](results/live_check.json) · [Validation selections, per-color results and athlete intervals](results/summary.json)
