# Planning with four alternating face rotations

On a two-face cube, any shortest solution can be expressed by alternating between the upper and right faces. A single rotation on one face is clockwise, anticlockwise, or a half turn. The same-face half turn costs two commands in a drill that forbids the single-command half turn. Both equivalent pairs of quarter turns remain available as candidate first commands. Four such rotations give 240 nodes at depths one through four (6, 18, 54, 162). Each node contains the exact distance for the corner puzzle and for the edge puzzle separately.

The move-typed graph embeds the two component distances and rotation identity. At each parent it combines separate messages from clockwise, half-turn, and anticlockwise children plus a pooled message. Its estimate corrects a classical backed-up component lower bound and includes the applicable rotation cost. Each message-update function shares its weights across all nodes at the same depth. The rewired control routes each child column to a different parent, preserving node features, relation types, degree, initialization seed and parameter count. The flat action-shared multilayer perceptron receives every descendant in a fixed ordering and the same deterministic backed-up distances. Each neural model sees identical optimal-command sets and full-solution-length training targets. Full-board labels are excluded from model inputs.

With 77,544 training decisions, the move-typed graph chose a shortest first command on 9,892 of 12,600 depth-7–11 test decisions (78.51%). Matched histogram boosting got 9,344 (74.16%), the rewired graph got 8,831 (70.09%), and validation-tuned classical lookahead got 8,020 (63.65%). The paired graph gains were 4.35 points [3.48, 5.21] over boosting and 8.42 points [7.48, 9.36] over rewiring. Intervals resample physical boards and keep their four rules together. Allowing six rotations in classical search examined up to 2,184 nodes and reached 77.79%. The graph's difference from that larger classical search was 0.72 points [−0.27, 1.72]. On 1,651 test boards without a training or validation symmetry representative, the graph got 68.44%, versus 58.34% for the rewired model. [Matched comparisons](assessments/typed_original_hard.json) · [Symmetry-group sensitivity](assessments/typed_symmetry.json) · [Validation and test classical depth curve](baseline/depth.json)

The short-range graph trained on depth 7–11 obtained 39.42% on a separate 4,800-decision depth-12–14 panel. On that panel direct boosting got 40.58%. With one additional alternating rotation ahead of the learned network, test accuracy on the original panel reached 79.94%, and two additional rotations reached 80.67%. The corresponding deeper-panel results were 39.42% and 41.71%. The one-extra-rotation setting minimized validation cross-entropy. These are first-command accuracies. [Depth extension](assessments/typed_lookahead.json)

## NVIDIA Tesla T4 replication

The Four-Macro Move-Tree Graph Neural Network uses a distance embedding, a mean and maximum over its children, and separate update weights at each move depth. It reached **79.13%** on the original test, versus **76.59%** for the shared multilayer perceptron and **68.60%** for the graph with its child edges rewired. The paired improvement was 2.55 points [1.72, 3.43] over the shared perceptron, 4.98 points [4.12, 5.87] over boosting, 10.54 points [9.60, 11.52] over rewiring and 1.35 points [0.35, 2.39] over the larger six-rotation classical search. All 37,800 GPU action predictions across the three models reproduced on CPU. On the symmetry-disjoint original subset, the graph got 68.31% and the shared perceptron 65.82%. [Paired results and depth breakdown](assessments/cuda_paired.json) · [GPU checkpoint replay](assessments/cuda_checkpoint_replay.json)

A four-coordinate average of the CUDA graph scored 79.21%, versus 78.01% for the shared perceptron and 74.67% for boosting under the same coordinate averaging. A validation-weighted combination of the graph and booster scored 79.82%. With two extra macro rotations of search ahead of the frozen graph, accuracy reached 80.91% on the original panel and 41.90% on the deep development panel. The original four-rotation setting had the lowest validation cross-entropy of the three neural search depths, so the deeper curves are exploratory. [Coordinate averaging](assessments/cuda_symmetry.json) · [Search depth sensitivity](assessments/cuda_lookahead.json)

## Reproduction

Use the project Python environment and a C++17 compiler. Set `DRILL` to the existing `restricted_drill` directory. Native preparation builds the independent component tables and does not build the combined full-cube table. The split archive stores one row for every board and command rule. The generated raw feature tensors can be recreated from the original split.

```sh
python features.py --drill "$DRILL" --cache /tmp/macro-data
python train_macro.py --data /tmp/macro-data --out /tmp/macro-net --device cuda
python typed.py --data /tmp/macro-data --out /tmp/macro-typed --device mps
python classical.py --data /tmp/macro-data --out /tmp/macro-baseline --trees
python deeper.py --drill "$DRILL" --out /tmp/macro-baseline
```

An installed CPU version of PyTorch can also run either neural trainer with `--device cpu`. All models use the same move masks and candidate grouping. Model selection uses validation cross-entropy. The Apple GPU ran the move-typed GNN (37,370 parameters) and its rewired copy. The T4 worker for the four-macro graph and action-shared perceptron is defined in `train_macro.py`. The 39-leaf boosted classifier was selected from two leaf limits and five temperatures using validation cross-entropy.

```python
from live import Policy
policy = Policy(drill=drill_path, network_dir="typed_out", baseline_dir="baseline")
scores = policy("typed", boards_uint64, grammar_uint8)
```

Pass `"typed_rewired"`, `"classical"` or `"boosted"` for the controls. To score multiple models on the same positions, call `policy.extract(boards_uint64, grammar_uint8)` once, then `policy.score(kind, features, grammar_uint8)`. Scores are in U, U2, U', R, R2, R' order. Higher scores are better.

## Additional controls and training coverage

On the 1,651 symmetry-disjoint original boards the graph improved over boosting by 5.60 percentage points (68.44% versus 62.84%). A separate boosted regressor trained on solved-distance labels, using the true distance for optimal actions and an approximate excess cost for suboptimal actions, scored 67.52% on the original panel. The boosted classifier remains the main tree baseline.

On a single warm CPU thread the move-typed graph took 0.889 milliseconds for an individual decision, compared with 0.207 milliseconds for the larger six-rotation classical search. In batches of 128, the medians were 0.074 and 0.319 milliseconds per decision. Each includes feature construction, excludes initialization, and uses five timing repetitions on the local laptop under concurrent experiments. [Timing distributions](assessments/typed_latency.json)

The broader run added 18,000 distinct training boards at unrestricted depths 12–15 (72,000 labeled decisions). The move-typed graph, shared multilayer perceptron, and rewired graph each trained from scratch for ten epochs with seed 9831 and used the combined validation set for checkpoint selection. Exact labels, model inputs and class targets match across the three arms. The broader boosted baseline fits its candidate scoring trees on all 149,544 training decisions. Hard development and confirmation boards are disjoint from training under the admissible face and rotation symmetries.

| Broader training policy | Original test, 12,600 | Hard development, 4,800 | Confirmation, 7,800 |
|---|---:|---:|---:|
| Move-Typed Four-Macro Graph Neural Network | 77.78% | 42.02% | 41.40% |
| Action-Shared Multilayer Perceptron | 74.71% | 41.44% | 42.44% |
| Rewired Move-Typed Four-Macro Graph Neural Network | 70.34% | 40.92% | 41.29% |
| Histogram Gradient Boosting | 72.67% | 42.54% | 43.04% |

[Split metrics and paired intervals](assessments/broad_comparisons.json)

Validation-weighted combinations of the original and broader move-typed graph produced 78.37% on the original test and 41.69% on the hard confirmation panel. Matched shared-perceptron and boosted combinations scored 42.35% and 43.04% on confirmation. [Validation-only mixture results](assessments/curriculum_fusion.json)

The expanded results use the original frozen benchmark and independently generated depth-12–14 panels. A substantial fraction of the original success does not transfer to longer scrambles.

```sh
python combine_depths.py --base /tmp/macro-data --hard "$PANELS" --out /tmp/macro-broad-data --drill "$DRILL"
python train_typed_shared.py --data /tmp/macro-broad-data --out /tmp/macro-broad --device mps
python classical.py --data /tmp/macro-broad-data --out /tmp/macro-broad-trees --trees
```
