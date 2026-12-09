# Inferring a speedcuber’s next corner–edge pair

The system observes a real solve at the start of a directly annotated insertion and after its first two physical turns. It ranks each remaining corner–edge pair as the target. The decision benchmark contains 9,126 training stages, 2,818 validation stages and 3,319 test stages from 59 held-out athletes. This experiment retains the earlier athlete and scramble split. Each stage supplies two observations.

## The graph and the hypothesis

Experienced cubers can prefer a pair that is visible or can be inserted while preserving the completed slots. A node in our graph describes the oriented positions of the candidate corner and its matching edge. Each piece has 24 oriented positions, giving 576 joint states. Every node has 27 outgoing labeled edges. Three turn the top face and 24 represent a side turn, a top turn and the inverse side turn, a common F2L trigger. All 27 preserve the cross. Dijkstra’s algorithm weighted by physical turn count gives a table for each of 16 possible sets of protected slots. The classical insertion rule chooses the available pair requiring the fewest turns in this grammar. Cases outside the connected component have a sentinel cost of 18. This distance describes the stated trigger grammar.

We express every candidate in the same target frame. The input tracks both pieces at three positions before the stage boundary, at the boundary and after each of the first two observed turns. At the boundary, the last three positions coincide. Features also include grip orientation, sticker visibility, recent motion, slot identity and protected-slot distances. Every coordinate comes from the observed prefix. Every arm knows the physical observations and candidate moves. The graph has additional fixed access to configuration adjacency. The configuration graph embeds all 576 nodes, pools neighbors into nine move types and transmits one or two rounds of messages. A candidate-specific scorer reads the resulting embeddings and the same tabular inputs supplied to the flat and candidate-shared perceptrons. A degree-preserving graph permutation, a self-update control and histogram gradient boosting provide additional comparisons.

The inverse-planning variant trains a second model on 64,263 physical actions from the training stages. It observes the candidate pair and preceding board in the candidate’s own coordinate frame and scores all 18 possible physical turns. The graph passes learned messages over the trigger graph and evaluates the resulting successor configurations for each action. The candidate-shared and flat perceptrons and a multiclass tree receive the same observed positions, possible successors and grip. At inference, every unsolved target is a hypothesis. Each hypothesis gives a likelihood for each of the first two actual actions. Validation chooses the weights for these two log likelihoods and a supervised choice prior. True target identities supervise only training. Action conversion was verified against direct sticker replay on 512 sampled steps.

## Reproduce

Use the project Python, scikit-learn and PyTorch dependencies. Run from the human-style planner directory. Saving intermediate caches outside the repository avoids retaining duplicate human trajectory data. The full-plan CLI requires Node for the existing CFOP stage generator.

```sh
python pair_intent/dataset.py --out /tmp/choices.npz
python intent_graph/features.py --data /tmp/choices.npz --output /tmp/pair-tracks.npy
python intent_graph/action_data.py --out /tmp/goal-actions.npz
python intent_graph/trees.py --data /tmp/choices.npz --tracks /tmp/pair-tracks.npy
python intent_graph/fit.py --data /tmp/choices.npz --tracks /tmp/pair-tracks.npy --trials graph:16:1:0.10 shared:16:1:0.10 flat:16:1:0.10 rewired:16:1:0.10 lookup:16:1:0.10
python intent_graph/fit.py --data /tmp/choices.npz --tracks /tmp/pair-tracks.npy --trials graph:24:2:0.20 shared:24:2:0.20 flat:24:2:0.20 rewired:24:2:0.20 lookup:24:2:0.20 --seeds 51 224
python intent_graph/analyze.py --data /tmp/choices.npz --tracks /tmp/pair-tracks.npy --direct-only
python intent_graph/goal_policy.py --data /tmp/choices.npz --actions /tmp/goal-actions.npz --epochs 10
python intent_graph/action_tree.py --data /tmp/choices.npz --actions /tmp/goal-actions.npz
python intent_graph/empirical.py --data /tmp/choices.npz --actions /tmp/goal-actions.npz
python intent_graph/residual.py --data /tmp/choices.npz --tracks /tmp/pair-tracks.npy --oof /tmp/pair-oof.npy
python intent_graph/analyze.py --data /tmp/choices.npz --tracks /tmp/pair-tracks.npy
python intent_graph/solve.py --scramble "R U2 F2"
python intent_graph/solve.py
python intent_graph/solve.py --pure
python intent_graph/check.py --actions /tmp/goal-actions.npz
```

The full solver chooses the shortest cross among the six colors, uses the trigger graph to select the next pair, and completes the remaining CFOP stages. The graph at inference observes the turns just used to build the cross. When past history is shorter than four turns, the scrambled starting position is used for missing observations. A clean independent simulator replayed all 240 graph paths and 960 candidate plans. The standalone graph averaged **57.10 turns**. The boosted-prior graph averaged **57.12 turns**, against **57.00** for the shortest first insertion with the same cross. These are complete solutions from official scrambles. The separate human agreement experiment evaluates each model on the same recorded human board.

[Standalone full sequences](results/full_solutions.jsonl.gz) · [Direct models and paired intervals](results/direct_summary.json)

## Architecture and hyperparameter choices

The compact direct network used width 16, one message layer and dropout 0.10. The wider variant used width 24, two message layers and dropout 0.20. On the common first seed the validation loss fell from 0.5240 to 0.4973. In the wider experiment seed 224 supplied an independent second fit. Rewired, self-update and candidate-shared controls used the same protocol. Masked scores distribute probability across the currently available targets. This coupled change in width, depth and regularization is a comparison of two configurations. Each fit retained its lowest validation cross entropy. These experiments reuse a previously inspected project test set.

A further architecture starts from gradient-boosted trees and learns a neural correction. We split the training observations into four folds by athlete. Each training row uses tree predictions from a fold where that athlete was excluded. We trained each neural correction on these probabilities, refit the final tree on the complete training split, and chose a mixture weight on validation from 0.0 to 1.0 in steps of 0.1. No test labels enter fitting or selection. The direct trees compared 15 and 31 leaves with 120 and 260 boosting iterations. Hyperparameters, seed curves, and confidence intervals are archived.

| Predictor | At stage boundary | After two turns |
|---|---:|---:|
| Shortest isolated-pair distance | 43.89% | 60.47% |
| Cross-preserving trigger distance | 57.03% | 54.96% |
| Previous physical pair graph | 68.94% | 91.65% |
| New flat multilayer perceptron | 67.37% | 73.49% |
| New candidate-shared multilayer perceptron | 69.66% | 88.37% |
| New configuration graph | 69.90% | 89.61% |
| Feature-matched boosted trees | 71.17% | 90.69% |
| Trees with flat neural correction | 71.38% | 90.60% |
| Trees with candidate-shared neural correction | 71.35% | 91.08% |
| Trees with configuration-graph correction | **71.47%** | 90.72% |

The cross-preserving trigger rule includes the physically solved slots in its search. It improved by 13.14 percentage points over the isolated-pair distance at the boundary. During an insertion a move can temporarily break the cross, which makes this trigger grammar less predictive. The conditional action model explicitly recognizes such intermediate steps.

The physical graph provides a relational inductive bias when data are scarce. We drew 10% of the training solves as complete trajectories, yielding 6,442 labeled turns. On 6,638 held-out first and second turns with the intended pair supplied, the configuration GNN’s mean action log loss was 1.228. The candidate-shared MLP reached 1.257, the standard MLP reached 1.250 and the rewired graph reached 1.252. The graph’s reduction against rewiring was 0.024 nats (paired 95% athlete interval 0.006–0.040). Full-data respective losses were 0.963, 0.985, 0.977 and 0.962. Both training sets used ten epochs; the 10% fit also received fewer optimizer updates. These data support the small-data advantage conditional on this training protocol and single seed. [Training fraction comparison](results/learning_curve.json)

Reproduce the low-data comparison with the following commands.

```sh
python intent_graph/goal_policy.py --out intent_graph/low_data --data /tmp/choices.npz --actions /tmp/goal-actions.npz --epochs 10 --fraction .10
python intent_graph/learning_curve.py --data /tmp/choices.npz --actions /tmp/goal-actions.npz
python intent_graph/action_accuracy.py --data /tmp/choices.npz --actions /tmp/goal-actions.npz
python intent_graph/replay_choices.py --data /tmp/choices.npz
python intent_graph/check_live.py --data /tmp/choices.npz
```

The boosted-prior graph gained **2.53 percentage points** on the previous physical graph at the stage boundary (paired 95% athlete interval -0.19 to 3.65). Its gain over the feature-matched tree was 0.30 points (-0.52 to 1.06). This experiment supports the richer representation and training formulation. The shared and rewired comparisons limit attribution to the physical edges. On the 240 common human cross prefixes, its first insertion matched the recording on 161 and all 240 suffixes solved the cube. [Human-prefix results](results/human_completions.json) · [Boosted-prior full solves](results/residual_full_solutions.jsonl.gz)

## Recognizing an insertion that is underway

With 64,263 goal-labeled training turns, the graph-based inverse planner recognized **93.37%** of 3,319 targets after two observed turns. That is 1.72 points above the previous pair graph (95% paired athlete interval 1.05–2.85), and 1.33 points above the matched flat inverse planner (0.91–2.08). The candidate-shared MLP reached 92.71% and the rewired graph reached 92.89%. The graph with a tree-residual choice prior reached 93.46%. The fully boosted inverse planner reached **93.55%**; a boosted prior and smoothed action counts reached 93.52%. The result supports modeling the likelihood of the early human turns under alternative goals. The GNN advantage depends on the comparator. These are recognition results after observing two actual turns. The next-pair recommendation before any turn is the separate boundary experiment above.

The live recognizer accepts the original scramble, the recorded human actions through the boundary or second face turn, the length of the prefix as of the boundary, and the cross color. Run `python intent_graph/recognize.py --help` for the interface. The inference check replays 24 held-out live decisions and reproduces the archived picks. [Recognition results and paired comparisons](results/summary.json) · [Known-target action accuracy](results/action_accuracy.json)
