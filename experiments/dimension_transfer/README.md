# What can a 3D cube teach a 5D solver?

A quarter-turn in five dimensions still has a simple description. Pick the layer to turn, then pick the plane in which to rotate it. That singles out **three active axes**. We trained a small graph neural network on ordinary 3D cubes and asked it to score higher-dimensional turns through those three axes. On 96 fresh six-turn 5D scrambles it returned **56 complete solutions**. Giving the very same weights an all-axis description yielded **10**. A linear model using the active axes solved **49**. The strongest evidence concerns how to represent the move.

[Full solution examples (PDF)](full-solution-examples.pdf) · [Complete move sequences (ZIP)](full_solution_sequences.zip) · [Run the solver](REPRODUCE.md)

## A complete 5D solve

This example starts from a solved 3×3×3×3×3 puzzle. Apply the first line to scramble it. The second line is the entire solution found by the seed-zero 3D-trained patch GNN using beam search. We supplied only the resulting 810 sticker colors to the search. A second implementation of move application replayed the answer and checked every sticker.

| | Turns, read from left to right |
|---|---|
| Scramble | `aDE ABC CAd aBD dBC bAE CAE bAc` |
| Learned solution | `bAe bCE CAe dBc aBd CAD aDe ABc` |

**How to read a turn.** The five coordinate axes are A, B, C, D and E. Uppercase names the positive direction and lowercase the negative direction. In `aDE`, select the outer layer on the negative A side and rotate it one quarter turn so that +D points toward +E. The inverse is `aDe`. This position contains a displaced sticker from every axis. A solution restricted to any four coordinate axes would leave the omitted axis’s facet colors in place, so all five axes are required. The example was chosen from successes to illustrate a complete path; aggregate rates include the failures. [More replayed examples](examples/short_solutions.json)

## Turning one face into a transferable input

On a side-three cube, one legal quarter-turn has a layer axis and two rotation-plane axes. Fixing the coordinates outside that triple splits the turned layer into parallel **3×3 grids of cubies**. There is one such grid in 3D, three in 4D, and nine in 5D. All grids rotate together under a single action. The full puzzles have 12, 48 and 120 legal quarter-turns. A later move can mix different grids.

The model sees a candidate move before choosing it. At each grid node, it measures how many stickers already show the correct color, how many would gain or lose that match, and how the turn changes the cubie’s displacement from home. The complete color set on a piece identifies its home coordinates for side length three. A shared graph layer combines each cubie’s features with those of adjacent cubies. We average embeddings within and across the grids and assign a single score to the move.

Two input conventions lead to a controlled experiment. **Active axes** computes the sticker and displacement statistics in the three axes selected by the move. **All axes** includes spectator coordinates in the same statistics and normalizes by the ambient dimension. The two definitions give identical inputs for every 3D state. Each pair of target evaluations therefore uses the *same trained weights*. This isolates a decision that ordinary 3D training data cannot resolve.

We trained three initializations on 16,384 distinct 3D walk endpoints, predicting the inverse of the last generating turn. That label is one valid undo move and can have equally good alternatives. We selected epochs on 2,048 separate 3D endpoints. Training and validation excluded the source test endpoints. All success results below require replay to the fully solved puzzle. [Patch model and training](patches/patch.py) · [Source-only controls](patches/controls.py)

## Comparing complete solves

Each cell below uses the same 48 starts for every method, a beam of four and a cap of generating length plus two turns. The main table uses no exact finishing lookup. Scrambles are canonical random walks conditioned on a misplaced sticker from each axis. The specified walk lengths are upper bounds on optimal distance. The archived whole-cube GNN and the new patch model have different training budgets and architectures. Comparisons between the two feature conventions within the patch model hold training, weights and search constant.

| Puzzle and scramble length | Archived 3D GNN | Patch GNN, active axes, three seeds | Same weights, all axes, three seeds | Active-axis linear model | Sticker count |
|---|---:|---:|---:|---:|---:|
| 3D, 6 turns | 46 | 28 / 26 / 30 | 28 / 26 / 30 | 13 | 0 |
| 4D, 6 turns | 22 | 17 / 17 / 21 | 14 / 16 / 0 | 16 | 7 |
| 5D, 4 turns | 0 | 45 / 42 / 40 | 23 / 19 / 0 | 45 | 32 |
| 5D, 6 turns | 0 | 26 / 25 / 25 | 9 / 12 / 0 | 29 | 8 |
| 5D, 8 turns | 0 | 7 / 10 / 6 | 4 / 1 / 0 | 7 | 0 |

![Fraction of complete solutions across three, four and five dimensions](results/transfer.png)

*Figure 1. Each point uses 48 starts. Lines for the patch GNN average three source training seeds. Shading spans the seed range. The all-axis and active-axis curves coincide in 3D. The older whole-cube architecture has the best depth-six result on its training puzzle, but its scores do not produce a single full 5D solve at these settings.* [All cells and control counts](results/summary.json)

**Fresh 5D confirmation.** After observing the exploratory results, we fixed seed zero, both feature conventions, the fitted linear baseline, width four and an eight-turn output cap. We drew 96 disjoint six-turn starts. The active-axis GNN solved **56/96**, its all-axis counterpart **10/96**, and the linear model **49/96**. Active-axis versus all-axis gave 48 wins and two losses on paired cases, a gain of **47.9 percentage points** (95% paired bootstrap interval +37.5 to +58.3). The graph model’s advantage over the linear scorer was **7.3 points**, with an interval from −1.0 to +15.6. This sample supports the representation effect strongly and leaves the additional benefit of nonlinear graph processing uncertain. [Fixed follow-up protocol](patches/confirm_protocol.md) · [All confirmation paths](patches/results/confirmation_paths.jsonl)

## What transfers to four dimensions?

**Solving positions that require all four axes.** We compared two groups of 4D positions at *certified shortest distances*. One group can be produced using a single three-axis subsystem. The other has misplaced stickers that rule out every such subsystem. At true distance eight and beam width 16, the frozen archived 3D GNN solved **16/48 four-axis positions** and **5/48 embedded positions**. Fifteen of its sixteen four-axis solutions were optimal. Sticker count solved zero in both groups. A random-weight GNN solved three four-axis cases. Matching shortest distance still allows the groups to have different numbers of good moves. [Exact-distance study, transcripts and proof](subspace/README.md)

**Separating 3D learning from built-in physics.** On an equally weighted set of exact 4D distances one through four, the archived 3D policy ranked an optimal first action highest **87.2%** of the time. A geometric heuristic using move-induced changes in home distance and sticker agreement reached **80.6%**. Rewiring the graph relations dropped the frozen model to 53.5%; zeroing its explicit move-change features dropped it to 14.3%. These interventions measure which inputs this trained network relies on. The geometric baseline actually had higher top-three coverage, 97.0% versus 95.7%. This diagnostic measures first decisions; the solve experiments measure complete paths. [Exact-label audit and per-depth results](geometry/README.md)

**Learning faster with a little 4D experience.** After 2,048 distinct 4D training examples, fine-tuning both the pretrained encoder and move head solved **65.6%** of 64 held-out six-turn scrambles across three seeds. The same architecture trained from scratch solved **34.4%**. The paired advantage was 31.3 percentage points (95% interval +21.4 to +41.7). Freezing the pretrained encoder and training a fresh head also outperformed a frozen random encoder with a fresh head, 47.9% versus 37.0%. This is evidence that training on 3D learned reusable representations inside the encoder, beyond the simulator’s built-in move descriptions. These policies received target examples and are evaluated separately from zero-shot transfer. [Adaptation experiments and full paths](adaptation/README.md)

## Longer scrambles and complete solutions

We generated eight 20-turn and eight 80-turn starts per dimension. Each start displaced stickers from every coordinate axis. The frozen archived policy solved **0/48** within a width-four beam and a twelve-turn cap. The active-axis patch policy solved **0/48** even with width eight, a 24-turn cap and an optional exact two-turn finish. The deep test covers seeded walks with these explicit budgets; the 80-turn generating length does not certify an 80-turn shortest solution.

To provide complete solutions for those same states, we passed just their sticker strings to Don Hatch’s constructive N-dimensional solver. The program returned all 48 solutions. We translated every turn and independently replayed each sequence in arbCube. Across the 16 starts per dimension, its outputs ranged from **184–296 turns in 3D**, **1,506–1,948 in 4D**, and **9,718–10,574 in 5D**. The generator’s inverse word would be a much shorter witness on these benchmark starts. It was withheld from both solvers. The long outputs illustrate the cost of a general constructive solution and give a reproducible reference for future learned search. [Hatch’s solver](https://www.plunk.org/~hatch/MagicCubeNdSolve/) · [3D example](examples/3D_80_turn_scramble.txt) · [4D example](examples/4D_80_turn_scramble.txt) · [5D example](examples/5D_80_turn_scramble.txt)

### Can a 3D policy improve a long solution?

We gave the 3D-trained scorer a different job. Starting from each of the 32 complete 4D and 5D constructive solutions, it searched for shorter ways to perform ten preselected eight-turn segments. We accepted a replacement only if it produced exactly the same permutation of every individually labeled sticker. We then replayed the assembled solution on the original scrambled puzzle.

Collapsing adjacent turns first saved **5,664 turns** from the original 188,838. On the 320 sampled segments, the frozen GNN saved **46 additional turns** across 14 complete solutions. The linear scorer also saved 46, and sticker agreement saved 36. In one 5D example, an 80-turn scramble took 9,718 constructive turns to solve. Adjacent simplification reduced that to 9,428, and the GNN shortened it to **9,424**. This shows a concrete role for a 3D-trained scorer on long higher-dimensional paths. The matched linear control achieved the same total savings. [All 9,424 turns of the 5D solution](refinement/results/example_5d.txt) · [Window selection, replay checks and paired results](refinement/README.md)

## Interpreting the result

The most transferable part in these experiments is a way of asking **what a move changes**. A small change in the coordinate frame supplied to a 3D-trained scorer can dominate the difference between a graph network and a linear model. The whole-cube architecture shows a complementary benefit: its learned features support exact decisions and sample-efficient adaptation on 4D. Both approaches still face a steep search horizon.

The empirical contribution is a controlled, full-state test of two higher-dimensional extensions of the *same* 3D-learned scoring rule. Classical algorithms already solve higher-dimensional cubes, and graph networks with dimension-independent geometric features have precedents. The present puzzle family uses fixed-frame, outer-layer, single-plane quarter-turns. MagicCube4D also offers other kinds of twists. These findings concern the specified generators and start distributions. [Hatch’s constructive algorithm](https://www.plunk.org/~hatch/MagicCubeNdSolve/) · [Satorras et al., ICML 2021](https://proceedings.mlr.press/v139/satorras21a.html) · [MagicCube4D move conventions](https://superliminal.com/cube/faq.html)
