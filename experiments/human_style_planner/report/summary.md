---
title: "Which graph connections help a Rubik’s Cube coach?"
date: "December 9, 2026"
fontsize: 11pt
geometry: [letterpaper, "margin=0.8in"]
colorlinks: true
linkcolor: teal
urlcolor: teal
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - |
    \makeatletter
    \renewcommand{\maketitle}{\noindent{\LARGE\bfseries\@title\par}\vspace{4pt}{\small CS224W · Type 1 preliminary report · \@date\par}\vspace{5pt}}
    \makeatother
  - \setlength{\intextsep}{5pt}
---

## Abstract

Can learning which turns follow each other help a Rubik’s Cube coach finish a scramble? We trained the **Four-Macro Move-Tree Graph Neural Network** on positions along complete solutions. On 12,600 two-face drills, it found a shortest solution in one attempt **68.60%** of the time. The **Action-Shared Multilayer Perceptron** reached 60.44%, **Histogram Gradient Boosting** 58.81%, and a classical rule looking ahead the same four rotations 51.14%. **Iterative Deepening A-Star Search**, which could try alternative paths, reached 98.44% with the graph’s per-case allowance for checking piece distances. On harder drills a separate **Six-Piece Pattern-Distance Graph Neural Network** found 7,317 shortest solutions in 7,800 cases using two attempts.

## 1. Can the coach commit to one turn at a time and still finish?

On a full 3×3 cube, the coach may turn only the upper and right faces. Four rule sets determine which half turns count as one command. We sampled 100,000 training positions paired with a rule, including intermediate positions on shortest routes. Exact search supplied the best first moves and the remaining distance after every legal move. The two previously studied evaluation panels had no starting board or symmetry equivalent in this training set.

The graph looks ahead four rotations. Each of 240 positions carries the distances to solve the corners alone and the edges alone. Each parent pools the mean and maximum of its three children. The perceptron reads the same positions in branch order. Boosted trees learn from their distances and summaries. The classical rule adds move costs and backs up distance estimates. Rewiring changes which positions send messages to each parent. Each policy commits to its next command, stops on a loop or at 24 commands, and can finish from the same four-command endgame.

| Method | Shortest full solves, depths 7–11 | Shortest full solves, depths 12–14 |
|:---------------------------|------:|-----:|
| Move-tree graph | **8,644 / 12,600** | **319 / 7,800** |
| Shared perceptron | 7,616 | 262 |
| Histogram gradient boosting | 7,410 | 215 |
| Rewired graph | 6,650 | 144 |
| Classical four-rotation rule | 6,444 | 141 |
| Classical six-rotation rule | 9,160 | 320 |
| Iterative Deepening A-Star Search, 240 positions total | 10,379 | 393 |
| Same search, graph’s total lookup allowance | 12,403 | 3,034 |

On moderate scrambles the graph beat the perceptron by **8.16 percentage points** (95% paired interval 7.23–9.13), boosting by **9.79**, rewiring by **15.83**, and the matched classical rule by **17.46**. The original first-move graph started well (79.13% shortest openings) but finished only 628 routes at shortest length. The revised graph returned 8,898 complete solutions, including 8,644 shortest. Classical search did better when allowed to backtrack. Each returned sequence was verified on all 54 stickers. [Methods, intervals and full sequences](../restricted_drill/performance/route_policy/README.md)

\newpage

## 2. What helps on the harder scrambles?

On deeper scrambles, separate corner and edge distances can hide the cost of solving them together. The **Six-Piece Pattern-Distance Graph Neural Network** looks ahead two commands. For each position it reads 16 tables, each tracking three corners and three edges, from four equivalent views of the cube. It learns how to weight legal continuations. The classical rule and learned baselines use those same tables.

We tested on **1,950 new boards**, equally divided among depths 12, 13 and 14 when both half turns count as one command. No symmetry-equivalent board appeared in training or validation. Each method tried all four command rules. It repeatedly chose one move, used the same exact four-command endgame, and stopped on a repeated board or after 24 commands. For two attempts we also solved the inverse position, converted that path back, and kept the shorter success. Every returned sequence had to solve **all 54 stickers**. We separately checked its length against the exact minimum.

| Policy on 7,800 cases | Shortest, one attempt | Shortest, two attempts | Solved, two attempts |
|:--------------------------------|-------------:|-------------:|-------------:|
| Six-piece graph | **6,907** | **7,317** | **7,575** |
| Shared perceptron | 6,894 | 7,303 | 7,555 |
| Histogram gradient boosting | 6,879 | 7,297 | 7,566 |
| Rewired six-piece graph | 6,757 | 7,200 | 7,552 |
| Classical six-piece rule | 6,744 | 7,209 | 7,547 |

With two attempts, the graph solved **97.12%** of cases and found a shortest solution on **93.81%**. It produced **108 more shortest solutions** than the classical rule (1.38 percentage points, 95% paired interval 0.87–1.90). Its leads over the perceptron and boosted trees were 14 and 20 cases, respectively. Both intervals include zero. Intervals resample physical boards, keeping each board’s four rules together.

**What helped?** Increasing training from 149,544 to 293,544 examples yielded 30 more shortest two-attempt solutions. First-move accuracy barely changed (91.13% to 91.06%). The seed, number of epochs and sampling mix also changed, so the gain cannot be attributed to data size alone. With a larger search budget of 32 expansions, the earlier six-piece graph and classical search found 7,745 and 7,742 shortest solutions. The value of learning depends on how much search the coach can afford.

**One complete, shortest solution.** Both half turns are available. Each token turns one face. A prime reverses the direction and a 2 denotes a half turn.

| | Sequence |
|:----------|:---------------------------------------------------|
| Scramble | `R U R2 U2 R U' R' U R2 U2 R' U2` |
| Solution | `U2 R U2 R2 U' R U R' U2 R2 U' R'` |

![Replay of the 12-command solution above. The middle view is the position after six commands.](figures/verified_full_cube.png){width=70%}

\newpage

## 3. Does a graph help coach an ordinary six-face solve?

An experienced speedcuber can recognize an instruction such as “insert this corner–edge pair.” Our original application takes a competition scramble and returns a starting grip, named stages and every turn to the solved cube. Here the training labels come from people. We replayed **10,089 reconstructed solves from 418 people** and kept athletes and rotation-equivalent starting boards in a single split. The policy trained on 283,146 recorded actions. The competition scrambles came from the World Cube Association. The move sequences came from video and solve reconstructions. [Reconstruction archive](https://github.com/Doritozz05/Cubalyze/tree/2c6fa215eec8eb13459e922d27029d3b05e55a5b/apps/web/public/recon-data)

The **Corner–Edge Pair Graph Neural Network** connects eight corner positions to twelve edge positions through 24 possible pair relationships. It combines piece colors and recent moves to predict the next action. On 108,566 decisions from 65 unseen cubers, the version with ten moves of history achieved **75.29%** accuracy. Trees with the same temporal network reached **72.02%**. Rewiring the piece connections lowered accuracy to **74.91%**. [Human-prediction results](../temporal_policy/README.md)

**Full plans.** The planner keeps three candidate partial plans after each stage and uses the learned policy to rank continuations. On **240 official scrambles**, it solved **all 240 in at most eight named instructions**. The plans averaged **63.39 face turns**, compared with 65.07 for a move-frequency model using the same search (1.68 fewer, 95% interval 0.89–2.45). The trees with the same temporal network averaged 64.00 turns, with an inconclusive difference. Starting the planner from a fresh process took a median of **1.74 seconds on 12 scrambles**. Human memorization and execution speed remain unmeasured. [Complete plans and timing protocol](../temporal_planner/README.md)

### Reading the graph in code

The PyTorch Geometric loader returns the human’s next move and a sticker graph. Each node carries six color indicators and 54 position indicators. [Dataset implementation](../data/pyg_dataset.py)

```python
from data.pyg_dataset import CubeTrajectoryDataset
turn = CubeTrajectoryDataset("data", source="human", split="test")[0]
assert turn.x.shape == (54, 60)
```

In the move tree, a parent pools the mean and maximum of its three children. This PyTorch Geometric example reproduces the two reductions used in batched training. [Move-tree implementation](../restricted_drill/performance/macro/train_macro.py)

```python
import torch
from torch_geometric.utils import scatter

def pool_children(children):  # three rows per parent, in tree order
    parent = torch.arange(len(children), device=children.device) // 3
    return [scatter(children, parent, dim=0, reduce=r) for r in ("mean", "max")]
```

**Conclusion.** Learning along legal move sequences improved single-attempt solving on moderate two-face drills. The harder results favor richer piece information or classical backtracking. On six-face human solves, the physical piece graph improved next-move prediction.

**Evidence and prior work.** Pattern tables and learned search have both been used for cube solving. This study tests what legal graph connections add when competitors receive the same inputs. [Experiment index and live solver](../restricted_drill/performance/README.md) · [Detailed experimental notes](technical_notes.md) · [Korf, 1997](https://cdn.aaai.org/AAAI/1997/AAAI97-109.pdf) · [Agostinelli et al., 2019](https://www.nature.com/articles/s42256-019-0070-z)
