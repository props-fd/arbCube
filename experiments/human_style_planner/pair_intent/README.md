# Which pair will a speedcuber insert next?

After completing a cross, a cuber chooses one of up to four corner–edge pairs to insert. The target is the identity of the next completed pair. We make one prediction at the beginning of the stage and a second after observing two face turns. The former can guide a practice plan. The latter measures whether a tutor can recognize a move already underway.

## Inputs and labels

We start from the public human reconstruction archive distributed with the project. A case requires a directly annotated cross, directly annotated consecutive first-two-layer stages, at least two unsolved choices, and a transition that adds exactly one pair while preserving all previously solved pairs and the cross. Future moves are used only to establish the target. The start state, current state and grip are the inputs. Only observed actions build the two-turn history. Examples from the last insertion are excluded because only one choice would remain. Scrambled starting states under rotation and athlete identities are disjoint across splits.

There are 9,126 training, 2,818 validation and 3,319 test stages. Each stage contributes two observations. The test stages span 1,466 solves and 59 athletes. At the boundary there are 2.89 remaining choices on average. One athlete accounts for 1,670 test stages. Results on the two observation times reuse the same stages.

The **Target-Pair Graph Neural Network** represents each unsolved candidate by its corner and edge. A shared function computes a message for the two partners and updates their node states. A readout compares the updated pair with the pooled available pairs. Placing each candidate in the same reference frame allows the model to learn from insertions in different slots. Location and grip preserve side preferences. The inputs include past and present oriented locations, the exact distance for the isolated pair, recent movement indicators, slot and grip. The distance uses breadth-first search on 576 states with all 18 turns and permits other pieces to move freely. The distance baseline chooses the nearest unsolved pair with uniform tie-breaking in the aggregate comparison.

The flat multilayer perceptron reads every feature in fixed slot order. A second perceptron shares its scoring function across candidates and uses the same pooling as the graph. A rewired graph swaps each corner's edge partner when computing messages while preserving degrees and parameter counts. Histogram gradient-boosted trees score the same candidates using the same information. Validation selects epochs and the tree configuration. The report also compares action forecasts from the previously trained next-turn graph and perceptron. Neither forecast uses future observed turns. Predicted face-turn probabilities, including a marginalization over one optional grip change, estimate which candidate pieces will move and how their distances will change.

## Run the experiments

Run from the human-style planner directory with the experiment requirements installed. The following commands reproduce the CPU reference run and full-solve comparisons. Use an empty output directory for independent refits to preserve archived checkpoints. The training program also supports CUDA and Apple MPS. The random seeds are 51 and 224. Each neural arm receives 1,728 updates per seed.

```sh
python pair_intent/dataset.py --out /tmp/pair-choices.npz
python pair_intent/train.py --data /tmp/pair-choices.npz --device cpu
python pair_intent/classical.py --data /tmp/pair-choices.npz
python pair_intent/evaluate.py --data /tmp/pair-choices.npz
python pair_intent/check_geometry.py --data /tmp/pair-choices.npz
python pair_intent/foresight.py --data /tmp/pair-choices.npz
python pair_intent/completions.py
python pair_intent/benchmark_solve_intent.py
python pair_intent/solve_intent.py "R U2 F2"
```

The last command accepts a new face-turn scramble, selects a shortest cross, ranks legal next insertions from its resulting board and prints a complete solution. The benchmark replays all candidates independently. The human-prefix experiment starts at the real cross boundary so every method has exactly the board the cuber was deciding from.

## Measured results

| Predictor | Before the first turn | After observing two turns |
|---|---:|---:|
| Shortest isolated pair distance | 43.89% | 60.47% |
| Flat multilayer perceptron | 64.48% | 79.00% |
| Candidate-shared multilayer perceptron | 68.03% | 91.41% |
| Histogram gradient-boosted trees | 68.42% | 91.62% |
| Rewired graph | 68.06% | 90.66% |
| Target-Pair Graph Neural Network | 68.94% | 91.65% |
| Trees with pretrained graph forecasts | 68.00% | 92.59% |
| Trees with pretrained perceptron forecasts | 67.79% | 93.10% |

The graph gained 4.46 percentage points over the standard perceptron at the stage boundary (95% paired athlete-bootstrap interval 3.26–7.34), and 12.65 points after two turns. The candidate-shared network and boosted trees came much closer. Validation selected the simpler trees over either forecast variant by joint-observation loss. Forecasts remain useful for recognizing an insertion already underway. The 6,000-replicate intervals, stage breakdowns, and athlete sensitivities are in [the primary metrics](results/metrics.json) and [forecast results](results/foresight.json).

On 240 human cross prefixes, 164 graph continuations, 149 flat continuations and 160 tree continuations chose the recorded next pair. The deterministic distance tie-break matched 95. All methods completed all 240 solves. On 240 official scrambles with no supplied human prefix, all graph-selected paths replayed from scramble to solved, averaging 57.27 turns versus 57.00 for the shortest first insertion. These results measure choice and legal completion. Human execution time was not collected. [Human-prefix paths](results/pair_plans.jsonl) · [Official full paths](results/standalone_plans.jsonl.gz)

The NVIDIA Tesla T4 replication trained all four methods with the same data and seeds. [Cloud job evidence, matched scores and full solutions](vertex/README.md)
