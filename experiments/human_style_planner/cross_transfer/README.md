# Can a graph guide a shortest extended-cross opening?

Given an official 3×3 scramble, find a shortest sequence that simultaneously solves the four down-face cross edges, the down-front-right corner, and its front-right edge. This six-piece goal is commonly called an extended cross or X-cross. The other pieces may be anywhere. The tool follows the opening with ordinary CFOP stages and independently replays every turn through to the solved cube.

The learned policy ranks candidate turns for iterative deepening A-star search. It never decides which states can be safely pruned. A maximum over fifteen exact four-piece pattern databases provides the admissible bound for every method. All search methods see the same children and apply identical move reductions. A larger expansion budget can establish the optimal solution even with a poor ranking. Wall-clock time includes policy inference and is recorded alongside node expansions.

## Data and controls

The training generator draws face-turn strings of uniformly selected lengths from 7 through 26 and rejects duplicate projected states. An exact search labels every possible first turn as on or off a shortest extended-cross solution. Of 70,000 training states, 69,999 had at least one remaining turn. Validation uses 4,000 separate states. An independent breadth-first search from the goal visited all 23,673 states through depth four and verified distances and entire optimal-first-turn sets on 2,001 sampled states including the goal.

Two evaluation sets use actual World Cube Association scrambles. The main panel contains 240 starts. The larger panel uses 6,492 further distinct states from 4,757 competitions after excluding states in training, validation and the main panel. These scrambles came from the repository’s previously collected official data. This experiment trains new models exclusively on generated, oracle-labelled states. Scrambles from the larger panel were used for different tasks elsewhere in this project.

Each of the fifteen nodes stands for a distinct subset of four of the six target pieces. Two nodes exchange messages when their patterns share three pieces. Each node receives its own identity, its ordinary pattern distance and the pattern distance after a proposed face turn. The same network scores all 18 turns. A rewired control permutes node identities relative to the overlap graph and preserves all graph degrees. A further experiment distinguishes the addition and removal of a corner or an edge in each message. Neither lookups nor transitions use extended-cross labels at inference.

The standard multilayer perceptron flattens the identical 19 × 15 distance array, uses two hidden layers, and predicts all move scores. The move-shared multilayer perceptron uses the same weights for each candidate turn and directly sees all fifteen current and successor distances. The graph and both multilayer perceptrons add a learned residual to the same hand-coded score. The neural methods use the same split, twelve epochs, minibatches of 384, optimizer schedule, and checkpoint-selection rule. A classical baseline ranks by the maximum exact pattern distance; a stronger baseline tunes mean-distance tie-breaking over nine weights using only the validation states. Fixed move order provides a standard iterative deepening A-star search control.

## Results

| Ranker | Optimal first turn, 6,492 competition starts | Shortest extended crosses within 32 expansions, 240 starts |
|---|---:|---:|
| Maximum pattern distance | 41.04% | 147 |
| Validation-tuned pattern distances | 64.97% | 171 |
| Standard multilayer perceptron | 65.57% | 167 |
| Move-shared multilayer perceptron | 67.41% | 176 |
| Pattern-overlap graph neural network | 68.04% | 171 |
| Rewired graph neural network | 68.05% | 175 |
| Graph with edge- and corner-specific messages | **68.39%** | 170 |
| Rewired graph with the same message types | 68.18% | 175 |

The graph with piece-specific messages gained 3.42 percentage points on the tuned classical score (95% paired competition-bootstrap interval 2.51–4.27), 2.82 points on the standard multilayer perceptron (1.92–3.76), and 0.99 points on the move-shared network (0.17–1.77). Its 0.22-point edge over its rewired control had an interval from −0.46 to 0.85. These are exploratory comparisons after trying two message types. A neural score has a per-node inference cost and improved first-move predictions do not guarantee faster search.

Changing the target stage had the clearest effect on the full product. The same deterministic later-stage solver averaged **60.85 face turns** when starting from a shortest ordinary cross and **54.98** with a shortest graph-guided extended cross. The paired saving was 5.87 turns (95% interval 4.95–6.80) across 240 fully replayed solves. The tuned classical extended-cross search returned a similar 55.12 turns. Only the extended-cross prefix has a shortest-path guarantee. See [whole-solve comparisons](results/whole_solve.json) and [the full sequences for every method](results/whole_solve_plans.jsonl).

## Reproduce

Use the human-style planner’s Python and Node dependencies, plus a C++17 compiler named `c++`. Run these commands from its top-level directory. The generated arrays need roughly 6 MB. They can be regenerated deterministically and are excluded from the repository.

```sh
python cross_transfer/check_oracle.py
python cross_transfer/prepare.py --cache /tmp/arbcube-xcross-arrays
python cross_transfer/train.py --cache /tmp/arbcube-xcross-arrays --models flat_mlp shared_mlp --device cpu
python cross_transfer/train.py --cache /tmp/arbcube-xcross-arrays --models graph rewired typed_graph typed_rewired --device mps
python cross_transfer/evaluate.py --cache /tmp/arbcube-xcross-arrays --limit 256 --full
python cross_transfer/whole_solve.py
python cross_transfer/large_official.py --cache /tmp/arbcube-xcross-arrays
python cross_transfer/evaluate.py --solve "L2 D' B' U' R' F2 B' R D2 F U2 F2 R2 D L2 D' B"
```

For the single-scramble solver the included graph checkpoint suffices. For training, set `--device cuda` on an NVIDIA GPU or `--device cpu` for a machine without a supported accelerator. The classical tables build locally and training labels are generated by an optimal solver. Every returned solution is checked independently by moving all 54 stickers on the original cube.

The evidence includes [per-scramble method outputs](results/per_start.jsonl), [240 full move sequences](results/full_plans.jsonl), [benchmark summaries](results/summary.json), [the larger WCA comparison](results/large_official.json), and [the independent label audit](results/oracle_audit.json).

The executable PyTorch Geometric implementation of the typed message update reads the archived graph weights. Running `python cross_transfer/pyg_overlap.py` checks every move score against the training implementation on all 240 official starts. Across 4,320 logits the largest absolute difference was 0.0000019. [PyTorch Geometric implementation](pyg_overlap.py) · [Two-turn lookahead experiment](../cross_lookahead/README.md)
