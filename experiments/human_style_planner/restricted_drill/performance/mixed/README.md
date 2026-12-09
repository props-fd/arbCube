# Learning from pattern databases that contain both corners and edges

The input is a full Rubik’s Cube scrambled with the upper and right faces. A suggested command counts as correct if it can begin any shortest complete solution under the current command rules. This experiment asks how well a learned network combines cheap distance estimates at successive legal moves. The exact full-board distances and the complete sets of shortest first moves supply training labels. At inference the scorers query tables built by solving smaller puzzles with selected pieces.

## How the graph works

The nodes represent candidate first commands and their legal continuations. Each node observes distances in mixed corner-and-edge patterns, plus the two existing estimates for all active corners alone and all active edges alone. The first command receives a learned message from its actual child boards. The network uses a weighted average that favors promising children and a second average across all children. The action-shared multilayer perceptron receives the same child arrays in command order. The rewired network changes which parent receives each second-command message, keeping its own architecture and the root's classical lower bound fixed.

Each table is built by breadth-first search starting from the solved configuration of its chosen pieces for each of the four command rules. A table is indexed by a pair of reachable subsystem coordinates. The same table can also be queried after interchanging U and R, reversing both turn directions, or combining these transformations. The transformed feature extractor works from the current board coordinates. The permutation is algebraically conjugated under the reflection or rotation and its move and grammar labels are mapped back. Four-view evaluation uses four times as many pattern queries as a single view.

| Mixed-pattern family | Distance entries across four rules | Distinct patterns | Four-view queries per candidate state |
|---|---:|---:|---:|
| Two corners and two edges | 725,760 | 16 | 64 |
| Three five-piece patterns and one four-piece pattern | 725,760 | 4 | 16 |
| Three five-piece patterns and two four-piece patterns | 771,120 | 5 | 20 |
| Three corners and three edges | 43,545,600 | 16 | 64 |

Each distance uses one byte. These sizes count the added mixed-pattern tables. The common corner-only and edge-only tables, indexing arrays, code, and framework memory also occupy space. The compact action graph adds 57,036 bytes of float32 parameters. A classical alternative spends those bytes on additional patterns and chooses its pattern allocation on validation. Its budget is assessed on incremental distance entries and learned parameters.

## Training and comparisons

The original panel has 3,150 held-out boards at unrestricted depths 7–11. The deeper panel has 1,200 boards at unrestricted depths 12–14. Each board produces four command rules. For depth-aware training we combine 19,386 original training boards with 18,000 additional deeper boards. Each minibatch represents both sets equally; shorter sets are resampled within an epoch. The two validations contain 2,423 and 1,600 boards. The checkpoint minimizes a weighted cross-entropy that gives the deeper panel two thirds of the weight. Every neural comparison receives the same move labels and an auxiliary objective based on the board's exact distance. For a legal move the child of a board at distance *d* either has distance *d−1* when the move is optimal or distance *d* or *d+1* otherwise. The auxiliary head predicts these possibilities. It is used only during training.

The tuned classical comparator combines a maximum pattern distance with the mean and a minimum over legal second turns. The boosted classifier trains on the same labels and uses the candidate's raw pattern features, bounds, and best continuation summaries. A validation grid tunes its weight relative to the hand rule and the logit scale. Configuration histories, predictions, parameter counts, provider runs for CUDA training, and the estimates on held-out boards are retained alongside the study.

## Results on first commands

| Model and feature budget | Original | Deeper |
|---|---:|---:|
| Classical four-piece rule, single view | 90.87% | 44.12% |
| Boosted four-piece rule, single view | 91.91% | 44.83% |
| Classical four-piece rule, four views | 97.35% | 49.94% |
| Shallow-trained four-piece graph, four views | 97.56% | 45.96% |
| Classical reallocated four/five-piece, four views | 99.25% | 54.58% |
| Classical six-piece rule, four views | 100.00% | 90.10% |
| Reallocated four/five-piece depth-trained move graph | 99.42% | 57.15% |
| Reallocated four/five-piece depth-trained shared perceptron | 99.31% | 54.40% |
| Reallocated four/five-piece depth-trained rewired graph | 99.23% | 53.58% |
| Six-piece depth-trained move graph | 100.00% | 91.92% |
| Six-piece depth-trained shared perceptron | 100.00% | 91.33% |
| Six-piece depth-trained rewired graph | 100.00% | 90.29% |
| Six-piece depth-tuned hand rule | 100.00% | 90.12% |
| Six-piece depth-trained boosting | 100.00% | 91.48% |
| Four-piece depth-tuned hand rule | 96.52% | 49.60% |
| Four-piece depth-trained boosting | 97.44% | 52.21% |

The compact single-view classical rule already improved the original first-command score from 52.82% with separate corner/edge estimates to 90.87% with mixed estimates. The compact boosted control reached 91.91%. Rotation/reflection reuse increased the classical accuracy to 97.35% with the same distance-table storage and four times as many queries. The strongest simple single-view classical six-piece rule achieved 12,595/12,600 on original boards, and the four-view version identified a shortest move on all 12,600. For deeper boards the four-view six-piece heuristic achieved 90.10%. These comparisons separate gains due to richer pattern distances and symmetry from gains due to learned graph messages.

On the four-view shallow-trained compact model the graph scored 97.56%, the matched shared perceptron 97.20%, the rewired graph 96.05%, and the same-feature hand rule 97.35%. The graph gain over rewiring was +1.52 percentage points (95% paired interval 1.19 to 1.85). The gain over the hand rule was +0.21 points (−0.09 to 0.52). Excluding all boards related to training/validation by the four symmetries leaves 1,651 boards. On that subset the four scores were 96.14%, 95.79%, 93.85% and 95.87%. [Sensitivity results](sym_sensitivity.json) · [Memory allocation sweep](classical/memory.json)


The frozen six-piece graph gained 1.81 percentage points over the four-view six-piece classical rule on the deeper panel (95% paired interval 1.12 to 2.50). By unrestricted depth, the graph gains were 0.44 points at 12, 1.31 at 13 and 3.69 at 14. [Depth breakdown](big_headline.json)


The single-view CUDA-trained graph with the compact tables reached 92.64% on the original panel, versus 91.52% for the action-shared perceptron, 91.91% for boosting, and 90.87% for the classical rule. Reallocating the compact graph's incremental distance-and-weight budget to three five-piece and two four-piece classical tables raised the classical result to 93.76%. On the strictly symmetry-disjoint 1,651-board subset, the graph reached 88.76%, compared with 87.28% for the perceptron, 88.14% for boosting, and 90.31% for the reallocated classical rule. [Original and symmetry-disjoint paired intervals](mixed_sensitivity.json)


Allowing the same classical six-piece scorer to examine one additional legal turn raised accuracy to 95.04% on deeper boards and 94.63% on the independent confirmation. The extra lookahead scored 100.00% on original boards. Its parameters were chosen by a two-to-one weighted validation accuracy on the two depth distributions. [Three-ply search sensitivity](threeply/three_ply.json)


In a warm batched CPU comparison, the median time per decision was 0.055 ms for the two-ply classical rule, 0.138 ms for the two-ply graph, and 0.248 ms for the three-ply classical rule. The five interleaved measurements used 960 validation decisions, batches of 64, and two PyTorch CPU threads. Shared root-observation generation and initialization were excluded. Other workloads were present on the same machine. [Recorded speed measurements](threeply/timing.json)


On the deeper panel, six-piece results were graph 91.92%, action-shared perceptron 91.33%, rewired graph 90.29%, and boosted model 91.48%. Board-clustered 95% intervals for graph gains, in percentage points, were 0.02 to 1.15 against the perceptron, 1.00 to 2.31 against rewiring, and -0.12 to 1.00 against boosting. The strongest boosting comparison remains inconclusive on this panel. [Six-piece paired comparisons](big_summary.json) · [Validation comparison for boosting regularization](big_controls/regularization.json)
## Use the trained six-piece graph

Use the same Python environment as the parent study. The following paths are examples relative to this experiment's directory. Supply the location of the existing restricted drill.

```sh
python use.py "R U R' U2 R' U R U R2 U2" --grammar 1 --drill /path/to/restricted_drill
```

For batched evaluation, `depth_live.init_policy("big_results/graph.pt",size=3)` returns a function of packed boards, grammar IDs and two-ply corner/edge observations. Use `classical_live.init_symmetry_ceiling(3)` for the large classical rule or `depth_live.init_policy(kind="boost",controls="big_controls",size=3)` for the corresponding boosted model. The original-study move and grammar encoding is used in all three.

## Reproduction

A C++17 compiler, NumPy, SciPy, PyTorch, scikit-learn, threadpoolctl and joblib are needed. The data generators can recreate the feature arrays from the exact board datasets already distributed with the project. Run from this experiment's directory and set the two directory variables to the original drill and the directory containing the new deeper panels.

```sh
python mixed.py "$DRILL" data2 --size 2
python run.py --data data2 --out single_view --device cuda --epochs 22 --seed 5931 --models graph shared rewired --test
python baseline.py --data data2 --test
python boost2.py

python mixed.py "$DRILL" data5 --size 5
python memory_trade.py
python mixed.py "$DRILL" data3 --size 3
python highmem.py
python budget_symmetry.py "$DRILL"
python five_sym.py "$DRILL" "$DEEP"
python hyper_control.py "$DRILL" "$DEEP"

python deep_prepare.py "$DRILL/dataset/train.npz" big/near_train.npz --size 3
python deep_prepare.py "$DRILL/dataset/validation.npz" big/near_validation.npz --size 3
python deep_prepare.py "$DRILL/dataset/test.npz" big/near_test.npz --size 3
python deep_prepare.py "$DEEP/hard_train.npz" big/far_train.npz --size 3
python deep_prepare.py "$DEEP/hard_val.npz" big/far_validation.npz --size 3
python deep_prepare.py "$DEEP/hard_panel.npz" big/far_test.npz --size 3
python depth_run.py --data big --out big_results --device mps --epochs 14 --batch 768 --models graph shared rewired --seed 8141
python depth_control.py --data big --out big_controls
python depth_control.py --data big --out big_controls_reg --regularized
python compare_calibrators.py
```

The included big_controls directory contains the validation-selected regularized fit. Reproduction writes the winner to big_selected. The compact depth-aware run uses `--size 2` in feature generation, 18 training epochs and the same depth objective. The alternative memory allocation uses `depth_mixed5_prepare.py`, with 13 epochs on the mixed-depth local training run. The compact single-view and compact depth-aware GPU replications are in the larger study's Google Cloud results. The high-memory models and these exploratory extensions trained on the local Apple GPU. The tree models ran on CPU.

For audit and diagnosis, `sensitivity.py` compares first-command outcomes on both the full original test set and only test boards without an equivalent training or validation board under the four cube symmetries. Confidence intervals resample whole boards or equivalence classes. `analyze.py` compares one row of four rules per physical board on the original and deeper panels. Post-training interpretation should distinguish performance with fixed tables and fixed lookahead from access to larger tables, more transformed queries, or full exact search.
