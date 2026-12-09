---
title: "Which graph connections help a Rubik’s Cube coach?"
date: "December 9, 2026"
fontsize: 11pt
geometry: [letterpaper, "margin=0.85in"]
colorlinks: true
linkcolor: teal
urlcolor: teal
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - |
    \makeatletter
    \renewcommand{\maketitle}{\noindent{\LARGE\bfseries\@title\par}\vspace{5pt}{\small CS224W · Type 1 project · Preliminary report · \@date\par}\vspace{6pt}}
    \makeatother
  - \setlength{\intextsep}{7pt}
---

## Abstract

A cube coach has to choose a useful next turn and explain how to finish. We studied both decisions. In a practice drill with two moving faces, the **Four-Macro Move-Tree Graph Neural Network** learned which future positions support each first turn. It chose a shortest first move on **79.13%** of 12,600 cases. The **Action-Shared Multilayer Perceptron** reached 76.59% and **Histogram Gradient Boosting** reached 74.16% with the same observations. On harder scrambles, the **Six-Piece Pattern-Distance Graph Neural Network** found **7,317 shortest complete solutions in 7,800 trials**, compared with 7,209 for the **Six-Piece Classical Pattern-Distance Ranker**. The other learned methods finished close to the graph. For ordinary six-face scrambles, the **Corner–Edge Pair Graph Neural Network** helped a separate planner produce complete, named practice instructions on all 240 competition starts.

## 1. Three questions about the same puzzle

Consider a practice session. A cuber wants to know why turning the right face is a better start than turning the top. A single score is hard to interpret. The comparison becomes concrete if one move leads to a useful continuation and the other forces an extra turn. Even on a nearly solved cube, a turn can fix a corner while disturbing an edge. A table that counts how far the corners are from home and another that counts the edges can each be exactly right about their pieces. Neither tells us whether the *same* sequence solves both groups. A move tree offers another clue. We can ask which positions actually follow each candidate turn and learn how to combine their estimates.

| Question | What an edge connects | What counts as success |
|:-----------------------|:---------------------------|:-----------------------------|
| Which first turn should the coach suggest? | A move to each possible next rotation | Any first command on a shortest solution |
| Can the coach finish a harder scramble? | A first command to its legal continuations | All 54 stickers solved, with shortest length checked separately |
| Can it produce a plan a cuber can recognize? | A corner position to adjacent edge positions | Predict the recorded action and return a complete staged plan |

All three experiments use a standard 3×3 cube. The first two restrict the moving faces so we can compute the true shortest solution for every test case. The third uses recorded human solves and ordinary competition scrambles. A person may choose a familiar sequence even when a shorter one exists, so agreement with a person and agreement with shortest-path search are different outcomes. We test both kinds of prediction and also run the suggested moves to completion. This lets us see where a local advantage survives successive decisions.

The classical starting point is a **pattern database**, which stores exact distances for selected pieces. Korf used these tables to guide optimal cube search. DeepCubeA learned a distance estimate from states generated outward from the solved cube and used it to prioritize paths at solve time. Our experiment gives a graph and its competitors the same projected positions, then changes which positions exchange messages. [Korf, 1997](https://cdn.aaai.org/AAAI/1997/AAAI97-109.pdf) · [Agostinelli et al., 2019](https://www.nature.com/articles/s42256-019-0070-z)

\newpage

## 2. How we define a move and build the datasets

**One board, four answers.** Start from a solved cube and turn the upper face halfway. In standard notation the scramble is `U2`. If an upper half turn is one command, the unique shortest solution is `U2`. If only quarter turns of that face are available, both `U U` and `U' U'` solve it in two commands. The board is identical. Its shortest length and its correct first commands have both changed.

We use the upper (U) and right (R) faces of a full 3×3 cube. A prime denotes a counterclockwise quarter turn viewed from outside that face, and a 2 denotes a half turn. Quarter turns in both directions are always legal. The four rules allow either neither half turn, only U2, only R2, or both as a single command. We report a board’s *depth* under the rule allowing both half turns. We evaluate a prediction under whichever rule was supplied with it.

**Exact supervision.** Let $d_g(s)$ be the fewest legal commands from board $s$ to the solved cube under rule $g$. A first command $a$ is a correct target precisely when $d_g(s\,a)=d_g(s)-1$. We label all such commands and store a complete shortest solution as a witness. Training on the set avoids penalizing a model for choosing a different, equally short route. Predictors receive piece distances and legal moves. The full-board reference distances supply the training targets and final length checks.

| Two-face dataset | Physical boards | Board–rule cases | Purpose |
|:-----------------------------|-------------:|--------------:|:---------------------|
| Original training, depths 7–11 | 19,386 | 77,544 | Train the four-rotation model |
| Original validation / test | 2,423 / 3,150 | 9,692 / 12,600 | Choose settings / evaluate first moves |
| Added training, depths 12–15 | 18,000 + 36,000 | 216,000 | Train the two six-piece versions |
| Deeper validation / development test | 1,600 / 1,200 | 6,400 / 4,800 | Select settings / check transfer |
| Final confirmation, depths 12–14 | 1,950 | 7,800 | Evaluate harder decisions and full solves |

The final confirmation has 650 boards at each depth. Swapping the faces or reversing both turn directions can produce equivalent boards. We excluded such matches across confirmation and every other split. The original test includes some equivalent boards, so page 4 also reports its symmetry-disjoint subset. Paired confidence intervals resample a *board* with its four rules together. A separate sticker-based search checked 96 sampled exact distances on each harder evaluation panel. [Data generation and split audit](../restricted_drill/performance/data/README.md)

**Human supervision.** For the six-face coach we replayed 10,089 community reconstructions from 418 people. We trained on 4,505 solves (283,146 actions), tuned on 1,453, tested on 1,764 and reserved 2,367 for the style evaluator. Athletes and rotation-equivalent starting boards stay in one split. Competition records supply scrambles. Reconstructions supply the turns people took. [Human data and attribution](../data/README.md)

The PyTorch Geometric dataset exposes the underlying 54-sticker observation for each decision. Its six color and 54 position indicators per sticker can be inspected before grouping the stickers into pieces. [Dataset implementation](../data/pyg_dataset.py)

```python
from data.pyg_dataset import CubeTrajectoryDataset
turn = CubeTrajectoryDataset("data", source="human", split="test")[0]
assert turn.x.shape == (54, 60) and turn.y.numel() == 1
```

\newpage

## 3. The Four-Macro Move-Tree Graph Neural Network

**What is a node?** A node is the position reached by a sequence of rotations, together with the cost of the last rotation. A *macro* combines consecutive turns of one face into a single net rotation. After choosing U, U2 or U', we need only consider R, R2 or R' next. Two successive rotations of the same face can always be combined or canceled. The cost still follows the practice rule. For example, a half turn can cost two commands. Four levels contain 6, 18, 54 and 162 positions, respectively, for 240 in total.

![Two branches of the four-level tree. After U the three continuations act on R. After R they act on U. Arrows point toward the parent because the network uses the future positions to score the earlier choice.](figures/move_tree.png){width=87%}

**What does a node know?** Two tables give the exact number of commands needed to solve just the active corners or just the active edges under the current rule. The larger distance is a lower bound on the remaining work. If the corners need five commands and the edges need four, solving the whole board takes at least five. The estimates cannot simply be added since one turn moves both kinds of pieces. The network encodes the two distances, their relationship, the move cost and a classical estimate backed up from the descendants.

**How does information move?** Starting at the leaves, each parent takes the mean and the componentwise maximum of its three children’s feature vectors. The mean describes the available continuations collectively. The maximum preserves a feature detected in just one child. A learned update combines both with the parent’s own features and estimate. Parents at the same depth share weights. After three upward updates, the head for each first rotation predicts a correction to its classical score. The model maps rotations back to legal first commands. When U2 costs two commands, either U or U' can start it.

The following PyTorch Geometric example reproduces the two reductions for one level. The training code uses a fixed tensor layout for the same operation. Consecutive triples are the true children of the same parent. [Training implementation](../restricted_drill/performance/macro/train_macro.py)

```python
import torch
from torch_geometric.utils import scatter

def pool_children(children):
    parent = torch.arange(len(children), device=children.device) // 3
    return [scatter(children, parent, dim=0, reduce=r) for r in ("mean", "max")]
```

**Training.** The target distributes equal probability across all shortest first commands. A second loss rewards predicting the correct solution length for these moves. The graph, rewired graph and perceptron trained for 12 epochs with the same seed, examples and 2,424 optimizer updates each on a Tesla T4. We selected each checkpoint by validation cross-entropy.

\newpage

## 4. What the move tree adds over strong baselines

**Classical lookahead.** At each projected position, a hand-designed rule scores the corner and edge distances. For the four-rotation run, validation favored the larger of the two distances, with an extra tie-break based on the position after the first rotation. Working back from the leaves, it finds the cheapest continuation after paying its command cost and combines that value with the current estimate. Validation chooses the component weighting and tie-break. A second run permits six rotations, increasing the number of positions from 240 to 2,184. This tests what more search buys without learning messages.

**Histogram Gradient Boosting.** Each legal first command becomes a candidate with a binary label indicating whether it starts a shortest solve. Small decision trees are fitted in sequence, each correcting earlier predictions. The inputs include the ordered raw distances in the candidate’s subtree, level summaries and several classical scores. At inference, the highest-scoring legal candidate wins. The classifier can learn nonlinear combinations of the observations without propagating a feature from child to parent.

**Action-Shared Multilayer Perceptron.** Each first rotation has 40 nodes in its subtree, counting the first position itself. We concatenate their features in a fixed order and apply the same fully connected network to each candidate. This preserves branch membership and gives the perceptron access to every descendant. It has 39,218 trainable parameters. The move-tree graph has 30,314.

**Rewired graph.** We shift each column of children to different parents while preserving all node features, three children per parent, the original classical score and the graph’s parameter count. Training starts again with these connections. The comparison measures the effect of routing learned information along legal continuations.

| First-move predictor | All 3,150 boards | 1,651 symmetry-disjoint boards |
|:----------------------------------------|-------------:|-----------------:|
| Four-Macro Move-Tree Graph Neural Network | **79.13%** | **68.31%** |
| Action-Shared Multilayer Perceptron | 76.59% | 65.82% |
| Histogram Gradient Boosting | 74.16% | 62.84% |
| Rewired move tree | 68.60% | 57.21% |
| Classical four-rotation lookahead | 63.65% | 52.59% |
| Classical six-rotation lookahead | 77.79% | 68.23% |

Each board contributes four decisions. Across the full test, the graph gained **2.55 percentage points** over the perceptron (95% paired interval 1.72–3.43), **4.98** over boosting (4.12–5.87), and **10.54** over rewiring (9.60–11.52). On symmetry-disjoint boards its lead over six-rotation classical search narrowed to 0.08 points (−1.61 to 1.77). [Paired results and subset analysis](../restricted_drill/performance/macro/assessments/cuda_paired.json)

**One disagreement, checked by exact search.** The scramble was `R2 U2 R U' R U' R U' R' U' R'` (test row 122). For the solution, U2 costs one command and R2 costs two. The graph chose R, the only first move that permits a 12-command solution. The perceptron, boosted trees, rewired graph and four-rotation classical rule chose U2. Six-rotation search chose U. Either alternative requires at least 14 commands. The graph’s choice permits `R U R U R' U R' U R' U2 R R`, a shortest solution. [Test boards and reference paths](../restricted_drill/dataset/test.npz)

On the deeper development boards the graph trained at depths 7–11 reached just **39.38%**, compared with **40.58%** for boosting. Looking ahead four rotations still leaves much of a deep solution unseen. This result motivated changing both the piece information and the training depths for the next experiment.

\newpage

## 5. The Six-Piece Pattern-Distance Graph Neural Network

A shortest route for the corners can require moves that undo progress on the edges. On deeper boards we therefore give the model a measurement that already captures some of this interaction. We also shorten the move tree to two commands and train on deeper examples. This is a second model and a different information budget. We compare it to baselines with access to the same tables.

**Build the tables once.** Choose three corners and three edges and track just those pieces. Starting from their solved positions, breadth-first search enumerates reachable arrangements in order of distance. The first visit gives the exact minimum for solving these six pieces under the selected command rule. Sixteen patterns cover different groups. Their distance tables for the four rules occupy 43,545,600 one-byte entries, in addition to the shared component tables and indexing code. A lookup can be exact for its own pieces while still underestimating the distance of the complete cube.

**Read the position in four ways.** Interchanging U and R, reversing both turn directions, or applying both transformations preserves the puzzle when the command labels and rule are transformed with the board. Querying the same sixteen tables in all four views yields 64 distances per visited position. The graph keeps the maximum and mean for each pattern and adds the corner-only and edge-only distances, giving **34 input values**. This trades additional lookups for more information without multiplying the table storage.

**Pass a message from the second command to the first.** The graph encodes the board after each legal first command, then the boards after each legal second command. It omits an immediate undo. With all six commands available, there are six first positions and 30 second-position occurrences. A small network scores each child. Its score determines how much weight the child gets in a weighted average, so promising continuations can count more. A second, unweighted average represents all legal continuations. The parent combines both messages with its own features to correct a fixed classical score. The highest-scoring legal first command is the recommendation. [Six-piece graph implementation](../restricted_drill/performance/mixed/depth_model.py)

**Teach both the action and the distance.** As on page 3, the main loss rewards all optimal first commands. An auxiliary head predicts how far the child is from the goal. From a board at distance $d$, an optimal command must reach $d-1$. A nonoptimal legal command must reach $d$ or $d+1$, since every command has a legal inverse. We credit either possibility for those children. The extra loss has weight 0.25 and supplies supervision during training. Live recommendations use the action score.

**Matched controls.** The **Six-Piece Classical Pattern-Distance Ranker** takes the largest raw distance at a board and adds 0.1 times the mean. It compares the first position’s score with the best second position’s score plus 1.5, then minimizes the larger value across candidate commands. **Histogram Gradient Boosting** learns from candidate distances, summaries over the second commands and their ranks. The **Action-Shared Multilayer Perceptron** flattens the first position and ordered child features and learns one shared scoring function. It has 44,945 parameters against the graph’s 44,386 and shares its training objectives. A fourth control reroutes the graph’s learned child messages while preserving the classical score.

**Reading the distance estimates.** On confirmation boards at depths 12, 13 and 14, the scaled graph chose a shortest first move on 97.69%, 92.35% and 83.15% of decisions. The classical two-command rule reached 97.19%, 90.69% and 79.81%. The clearest separation from that rule occurs at depth 14. At the same depth the shared perceptron reached 83.46%, illustrating how informative these tables are even without message passing. [Results by depth](../restricted_drill/performance/evaluation/results/scale_summary.json) · [Baselines and training records](../restricted_drill/performance/mixed/README.md)

\newpage

## 6. From a move recommendation to a complete solve

**One attempt.** Starting from a scrambled board, choose the highest-ranked legal command, apply it and score the new board. Stop if a board repeats or the plan reaches 24 commands. Once within four commands of the goal, a small exact table supplies the remaining turns if the suffix fits within the 24-command limit. Every method gets the same endgame and command limit.

**Two attempts.** We also run the same policy on the inverse board. To construct it, reverse the scramble and invert each turn. A solution of the inverse board can be converted into a solution of the original board by reversing and inverting its moves. We retain the shorter successful sequence. Both attempts run independently. Each returned sequence must solve all 54 stickers, and an independent exact distance determines whether its length is shortest. [Solver and per-scramble records](../restricted_drill/performance/solutions/README.md)

| Method on 7,800 confirmation cases | Shortest first move | Shortest, one attempt | Shortest, two attempts | Any solve, two attempts |
|:---------------------------|---------:|---------:|---------:|---------:|
| Six-piece graph | **91.06%** | **6,907** | **7,317** | **7,575** |
| Shared perceptron | 91.04% | 6,894 | 7,303 | 7,555 |
| Histogram gradient boosting | 91.00% | 6,879 | 7,297 | 7,566 |
| Rewired six-piece graph | 89.82% | 6,757 | 7,200 | 7,552 |
| Classical six-piece rule | 89.23% | 6,744 | 7,209 | 7,547 |

The graph produced **108 more shortest solves** than the classical rule in two attempts (1.38 percentage points, 95% paired interval 0.87–1.90). It produced 117 more than the rewired graph (1.50 points, 1.01–1.99). The corresponding leads over the perceptron and boosting were 14 and 20 cases. Both intervals include zero. The 7,575 verified returns include 7,317 shortest routes and 258 longer ones. For 225 cases neither attempt returned a solution.

**What changed with more training and search?** The 293,544-example run yielded 30 more shortest two-attempt solves than the 149,544-example run (0.38 points, 95% interval 0.05–0.72). First-move accuracy went from 91.13% to 91.06%. The seed, sampling mix and epochs also changed, so this does not isolate the effect of data size. More classical search helped substantially. Giving the classical ranker one extra command of lookahead reached 94.63% first-move accuracy. In a separate 32-expansion search, the earlier six-piece graph and classical rule reached 7,745 and 7,742 shortest solutions, respectively. [Scaling results](../restricted_drill/performance/evaluation/results/scale_summary.json) · [Larger search budget](../restricted_drill/performance/solutions/anytime_big)

**A verified 12-command solve.** With both half turns enabled, the scramble is `R U R2 U2 R U' R' U R2 U2 R' U2`. The graph returned `U2 R U2 R2 U' R U R' U2 R2 U' R'`. The complete sequence ties the exact minimum of 12.

![A complete graph-guided rollout. The middle view shows the state after the first six commands.](figures/verified_full_cube.png){width=64%}

\newpage

## 7. Learning human moves on the physical piece graph

On an ordinary six-face scramble, the coach follows recognizable stages. First make a cross on one face, then insert four corner–edge pairs to finish the first two layers, orient the last-layer pieces and put them into their final positions. This is the **Cross, First Two Layers, Orientation of the Last Layer, Permutation of the Last Layer** method (CFOP). The label for imitation is the action the cuber actually took. An equally good alternative receives no next-action credit.

**Corner–Edge Pair Graph Neural Network.** The board has eight corner nodes and twelve edge nodes. An edge in the graph joins positions that can share a corner–edge pair, giving 24 relationships. For each, the network reads the ordered sticker colors relative to the centers and tests whether the two colors on the shared faces agree. A learned function encodes the pieces and their agreement. Each piece averages messages from its incident pairs. The readout retains the positions of pieces and pairs so the recommendation is expressed in the cuber’s current grip.

![One corner and its three neighboring edges after a right-face turn. The two sticker comparisons for each pair are inputs to the message function. Agreement is a local cue a pair may be useful.](figures/physical_pairs.png){width=95%}

**Recent moves and controls.** Two identical-looking boards can occur during different familiar sequences. A frequency model counts which move usually follows a suffix of up to ten actions, falling back to a shorter suffix when needed. A temporal neural network embeds those ten recent actions and estimates the next action both overall and conditional on the stage. Validation learns how to combine these predictions with the piece graph. The tree comparator uses boosted decision trees on oriented piece features and receives the same temporal network. The rewired comparator retains node degrees but changes which pieces exchange messages and which sticker pairs are compared.

| Next-action predictor | Accuracy on 108,566 held-out human actions |
|:----------------------------------------------|------:|
| Frequency of moves after up to ten past actions | 51.11% |
| Piece-feature boosted trees with the temporal network | 72.02% |
| Rewired piece graph with the temporal network | 74.91% |
| Physical piece graph with the temporal network | **75.29%** |

Held-out actions come from 65 cubers. The physical graph’s advantage over trees was **3.27 percentage points** (95% interval 2.71–3.51). The physical-versus-rewired difference was **0.38 points** (0.18–0.55). These intervals resample entire athletes. On 66,671 directly recorded turns from previously unseen board configurations, the graph reached 74.47% and the same-history trees 70.17%. [Policy and comparisons](../temporal_policy/README.md)

\newpage

## 8. From a human-move model to a six-face practice plan

A **beam search** builds a plan stage by stage. It considers cross colors, pair insertions and last-layer algorithms, keeping three promising partial plans after each stage. Candidate scores combine the predicted moves in the current grip, a move-frequency score in the original grip and a length penalty. Replacing the graph with the frequency or tree policy gives each the same stage generator and beam width. The rule-based solver follows a fixed sequence of stage routines and uses its own legal move selection. All returned moves are replayed independently.

| Planner on 240 official scrambles | Complete solves | Mean face turns | Mean style score |
|:---------------------------------------------|------:|-------:|------:|
| Graph-guided stage search | 240 | **63.39** | −1.510 |
| Stage search with the same-history trees | 240 | 64.00 | −1.508 |
| Stage search with move frequencies | 240 | 65.07 | −1.539 |
| Rule-based stage solver | 240 | 65.78 | −1.823 |

The style score is mean log probability per turn under a separate evaluator trained on other people. Higher values indicate more typical sequences by that measure. The graph used **1.68 fewer turns** than the frequency baseline (95% interval 0.89–2.45 fewer). Its 0.61-turn lead over trees was inconclusive. Every graph plan fit in eight named instructions. Median time was 0.12 seconds once loaded and 1.74 seconds across 12 fresh starts. Timing measures computation. Human memorability and execution speed remain open questions. [Planning protocol and timing](../temporal_planner/README.md)

**One complete plan.** Beijing Summer 2018 final, group B, scramble 2. Keep the original grip with D down. Here F, B and L denote the front, back and left faces. The input is `U' F D R F' B2 R' F L2 U' B R' D2 R2 U2 B2 R U2 L`. This example was selected for a short plan with no grip change. Read the rows in order to replay every turn.

| Named stage | Returned face turns in the original grip |
|:---------------------|:------------------------------------------------------|
| Make the bottom cross | `U R D F' D'` |
| Insert back-right pair | `F U F' B U B' U R' U' R` |
| Insert front-left pair | `U' F U F'` |
| Insert front-right pair | `U L U L' U' F' U' F` |
| Insert back-left pair | `L2 U2 L' U' L U' L2` |
| Orient the last layer | `U' L' U' L U' L' U L U L F' L' F` |
| Align the final layer | `U2` |

All 48 face turns solve the scramble. A short-path solver answers a different practical question. Kociemba’s two-phase search first reaches a restricted set of positions, then finishes with a smaller set of moves. On the same 240 starts it averaged **20.8 turns**. In a separate 1.8-second CPU search per start, DeepCubeA solved 124/240 with a mean of 34.6 turns among successes. These search methods optimize short paths. The staged coach prioritizes recognizable instructions. [Full plan records](../temporal_planner/guided/physical.jsonl) · [Kociemba’s two-phase method](https://kociemba.org/cube.htm)

**Conclusion.** The strongest graph-specific result is on the controlled first-turn task, where rewiring costs 10.54 points. On complete two-face solves, correct connections improve shortest-route counts relative to a matched classical rule. On ordinary competition scrambles, the graph improves imitation and yields complete plans, with smaller differences among the strongest planners. [Code, checkpoints and solutions](../restricted_drill/performance/README.md) · [Detailed experimental notes](technical_notes.md) · [Three-page summary](summary.pdf)
