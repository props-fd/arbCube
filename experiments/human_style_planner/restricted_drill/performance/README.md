# Graph-guided Rubik’s Cube solving

Can a graph neural network choose better moves, and do those choices produce shorter complete solves? This CS224W study uses a full 3×3×3 cube scrambled on the upper and right faces. Four practice rules vary which half turns count as one command. A correct first move can begin *any* shortest solution under its rule. A shortest complete solve must reach the solved configuration on all 54 stickers and match a separately computed exact distance. [Data, splits and exact reference solutions](data/README.md)

[Academic report (PDF)](../../report/report.pdf) · [Verified full solution from the scaled model](solutions/cli_example_wide.json)

## Learning to finish a route

On 12,600 moderate cases, the graph trained on 100,000 route positions found **8,644 shortest full solutions in one attempt**. The shared perceptron found 7,616, boosted trees 7,410, the rewired graph 6,650 and the matched four-rotation classical rule 6,444. Classical backtracking found 12,403 at the graph’s total piece-distance lookup allowance. The four-rotation graph found only 319 shortest routes on 7,800 harder cases. [Full comparison, replayable sequences and live solver](route_policy/README.md) · [Short report](../../report/summary.pdf)

## Where the graph helps

**Choosing a first move.** On 3,150 test boards at depths 7–11, under all four rules, the **Four-Macro Move-Tree Graph Neural Network** identified a shortest first command in **79.13%** of 12,600 decisions. The network passes messages from future rotations to the move that reaches them. Every comparator could inspect the same corner and edge distances across all 240 nodes. The matched shared multilayer perceptron reached **76.59%**, histogram gradient boosting **74.16%**, and the tuned classical search rule **63.65%**. Rewiring the graph’s edges dropped accuracy to **68.60%**. The graph gained **2.55 percentage points** over the perceptron (95% paired interval 1.72–3.43) and **4.98** over boosting (4.12–5.87). A larger classical search inspecting up to 2,184 nodes reached **77.79%**. [Architecture, checkpoints and controlled comparisons](macro/README.md)

**Solving the whole cube.** A second graph used distances for groups of three corners and three edges. Each policy repeatedly chose one command and had access to the same four-command endgame. On **1,950 independent boards at depths 12–14**, each tried under four rules, the initial six-piece graph completed **7,237** of 7,800 single attempts. **6,900 were shortest**. All returned sequences were replayed. [Protocol and sequence archives](solutions/README.md)

| Policy on the same 7,800 confirmation cases | Shortest complete solves, one attempt | Shortest complete solves, two attempts |
|---|---:|---:|
| Six-piece graph neural network | **6,900** | **7,287** |
| Action-shared multilayer perceptron | 6,846 | 7,252 |
| Validation-selected histogram gradient boosting | 6,831 | 7,262 |
| Classical six-piece heuristic using all four symmetry views | 6,744 | 7,209 |
| Same graph with rewired connections | 6,749 | 7,190 |

For one attempt the graph gained **2.00 percentage points** over the classical heuristic (95% paired interval 1.37–2.63), **0.88** over boosting (0.40–1.38), and **0.69** over the perceptron (0.21–1.18). Two attempts try the board and its inverse and select the shorter verified solution. The two-attempt graph–boosting interval includes zero. With a larger budget of 32 search expansions, the classical heuristic and graph produced **7,742** and **7,745** shortest solutions, respectively. [Single-attempt records](solutions/confirmation) · [Two-attempt records](solutions/two_end_confirmation) · [Larger search budget](solutions/anytime_big)

**Increasing training data.** The expanded six-piece model trained on **293,544 distinct board–rule decisions**. On the harder confirmation boards it chose a shortest first command **91.06%** of the time, compared with **91.04%** for its matched perceptron, **91.00%** for boosting and **89.82%** for its rewired copy. On the same 7,800 cases the expanded graph returned **6,907 shortest full solves** in one attempt. Two attempts returned **7,575 complete solutions, including 7,317 shortest**, a gain of **1.38 percentage points** over classical (95% paired interval 0.87–1.90). The scaled shared perceptron returned 7,303 shortest and boosting 7,297. Their paired differences from the graph include zero. Scaling added 30 shortest two-attempt solves over the initial graph (0.38 points, interval 0.05–0.72). [Mixed pattern experiments](mixed/README.md) · [Cloud training records](cloud/README.md)

## Try a complete solve

Run this command from the directory containing this README with the project Python environment. The six-piece graph returns its legal move sequence and verifies every sticker. This archived example takes 12 commands with the initial graph. [CLI output](solutions/cli_example_graph.json)

    python solutions/cli.py "R U R2 U2 R U' R' U R2 U2 R' U2" --grammar both --model graph

Use the data guide to regenerate the splits, the evaluation guide to reproduce paired comparisons, or the two-sided search study to inspect a separate graph architecture. [Data preparation](data/README.md) · [Evaluation](evaluation/README.md) · [Two-sided search](dual/README.md)
