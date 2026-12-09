# A capacity-matched multilayer perceptron for human next-action prediction

Given a held cube and the preceding two moves, predict the human's next annotated action among 18 face turns and nine grip rotations. The **Flat Piece Multilayer Perceptron** is a fully connected baseline. It reads the same occupied piece slots, oriented colors, trained 216-entry cubie codebook, center colors, two previous actions and smoothed action prior as the **Corner–Edge Pair Graph Neural Network**. The flat network also receives all 96 deterministic corner–edge match indicators supplied to the graph, including whether each side sticker matches its neighbor. Each model learns its own codebook. Features occupy a fixed slot order. The dense network learns interactions through fully connected layers. The graph additionally shares a learned function over the physical corner–edge contacts, returns those messages to the cubies, and retains each pair's message for the readout.

The two models have 350,320 and 350,347 trainable parameters, respectively. Both use the same 283,146 training decisions, move/stage/remaining-turns loss, chronological two-turn history, training indices in the same order, two initialization seeds, 384-action batches, learning-rate schedule, dropout rate, optimizer, weight decay, gradient clipping, and 4,320 updates per seed. Each fit saw 1,658,880 action presentations. Both selected checkpoints on the same 8,192 validation actions by negative log likelihood. The two retained graph checkpoints each used the original budget. An earlier, separately reported longer continuation on the first graph seed did not improve its validation score. The graph checkpoints are the archived original fits. The dense runs used the local Apple GPU. Different hardware implementations can cause small numerical differences.

| Test measure | Flat Piece Multilayer Perceptron | Corner–Edge Pair Graph Neural Network | Graph gain, athlete-bootstrap 95% interval |
|---|---:|---:|---:|
| 108,566 actions, two-seed ensemble | 74.56% | 75.14% | +0.58 points [0.23, 0.69] |
| Same actions, two-seed ensemble with retrieval | 75.60% | 75.96% | +0.36 points [0.19, 0.54] |
| 66,671 observed turns on rotation-novel boards, two-seed ensemble | 73.84% | 74.49% | +0.65 points [0.17, 0.81] |
| Same unfamiliar observed turns, ensemble with retrieval | 74.72% | 75.15% | +0.43 points [0.29, 0.67] |

The test set contains 65 athletes. Intervals use 8,000 paired repetitions resampling whole athletes. On unfamiliar boards the graph's retrieval-only predictor reaches 71.02% versus 70.30% for the dense embeddings (difference +0.73 points, interval 0.47–1.30). For both methods, validation independently selected 64 neighbors, temperature 0.015 and probability mixture weight 0.26. Each method searches its own normalized 160-dimensional seed-737 activations and mixes retrieved probabilities with its own two-seed ensemble. The earlier 76.01% graph result had a different base policy with a longer action history. The table gives the directly matched comparison.

## Full solutions

On the 240-scramble practice panel, the graph placed the recorded cross color and first turn in its three suggestions for **129/240 starts (53.75%)** and the perceptron did so for **126/240 (52.50%)**. The paired difference of **1.25 points** has a 95% athlete-bootstrap interval of **−1.84 to +4.41**. With one suggestion the graph matched 68 starts and the perceptron matched 69. Both ranked the same 7,616 replay-verified full solutions. On all 1,676 directly labeled human starts, before restricting the choices to available plans, both predicted the single recorded opening on 27.03% of starts. These results support a gain over the classical exact-distance baseline, which reached 45.00% top-three on the practice panel. The graph and perceptron are too close to distinguish on this panel. It contains 34 athletes, including one who contributed 129 scrambles.

## Reproduce

From the human_style_planner directory, use the project dependencies. Both training and embedding evaluation accept `--device cuda`, `--device mps` and `--device cpu`.

```sh
python mlp_baseline/train_flat.py --device mps
python mlp_baseline/compare.py --device mps
python mlp_baseline/opening_control.py
python mlp_baseline/opening_control.py --solve "R U2 F2" --k 3
python mlp_baseline/verify.py
```

The first command writes the two dense checkpoints, per-seed fit logs, test metrics and a check of the gradient and optimizer device. The second recomputes both graph and MLP predictions, chooses the ensemble fraction and neighbor settings on validation, then writes per-row correctness and paired test intervals. The third applies the dense network's frozen ensemble to the existing joint-opening planner. It uses the same exact cross-distance features, legal candidates, grip marginalization and calibration procedure as the graph model. It checks that the original graph rankings and candidate counts reproduce for every scramble. The solve command emits fully verified machine-readable plans and readable stage instructions. The final audit compares all input features with the graph model, checks saved per-action scores against the published means, and independently replays all 720 archived MLP plans. In all commands `--root` overrides the parent directory containing the corpus and graph checkpoints, while `--output` chooses the directory for the dense checkpoints and results.
