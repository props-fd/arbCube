---
title: "Which graph connections help a Rubik’s Cube coach?"
date: "December 9, 2026"
fontsize: 11pt
geometry: [letterpaper, "margin=0.76in"]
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

Can learning which turns follow each other help a Rubik’s Cube coach finish a scramble? We trained the **Four-Macro Move-Tree Graph Neural Network** on positions along complete solutions. In 12,600 two-face drills it found a shortest solution in one attempt **68.60%** of the time. The **Action-Shared Multilayer Perceptron** reached 60.44%, **Histogram Gradient Boosting** 58.81%, and the **Classical Four-Rotation Lookahead Rule** 51.14%. **Iterative Deepening A-Star Search** could try alternative paths and reached 98.44% with the graph’s allowance for checking piece distances. On harder drills, the **Six-Piece Pattern-Distance Graph Neural Network** found 7,317 shortest solutions in 7,800 cases using two attempts. On ordinary six-face scrambles, the **Corner–Edge Pair Graph Neural Network** helped a stage planner return complete practice instructions on all 240 starts.

## 1. Three questions about the same puzzle

Suppose a coach must recommend U (turn the upper face) or R (turn the right face). One move can bring a corner home while displacing an edge. Separate tables tell us how many commands the corners and edges each need. The tables can both be right while favoring incompatible continuations. The first two models learn how to combine those clues along legal paths. A human coach also cares about which moves a cuber will recognize. The third model learns from the spatial relationships between pieces and from recorded human turns.

| Model and input | What an edge means | What the model predicts |
|:----------------------|:-------------------------|:---------------------------|
| Four-Macro Move-Tree Graph Neural Network. A two-face board plus the allowed commands. | Adding one rotation of the other face extends a move sequence. | Estimated cost per first command. Recommend the lowest. |
| Six-Piece Pattern-Distance Graph Neural Network. The same board and rule, with distances for mixed groups of pieces. | A legal second command extends a first command. | A score for each first command. Recommend the highest. |
| Corner–Edge Pair Graph Neural Network. A six-face board in the cuber’s grip and recent moves. | Two physical positions share the two faces of a possible corner–edge pair. | Probabilities of 27 human actions, used to rank the turns in a staged plan. |

**What is being evaluated?** For the two-face drills the correct answers are all moves that can begin a shortest solution. Repeated decisions produce a complete route or a failure. For human imitation the label is the action a particular cuber actually took. For six-face planning we evaluate whether the entire sequence solves the cube, how long it is and how likely its moves are under a separate model of human solves. A single next-move prediction and a verified full solution therefore have separate scores.

A **pattern database** stores the exact number of moves needed to solve selected pieces. Korf used these tables to guide optimal search. DeepCubeA trained a network to estimate distance and used that estimate to select paths. We test how much the links between legal continuations add when several policies observe the same distance tables. [Korf, 1997](https://cdn.aaai.org/AAAI/1997/AAAI97-109.pdf) · [Agostinelli et al., 2019](https://www.nature.com/articles/s42256-019-0070-z)

\newpage

## 2. How we define a move and build the datasets

**One board, four answers.** Start from a solved cube and turn the upper face halfway. In standard notation the scramble is `U2`. If an upper half turn is one command, the unique shortest solution is `U2`. If only quarter turns of that face are available, both `U U` and `U' U'` solve it in two commands. The board is identical. Its shortest length and its correct first commands have both changed.

We use the upper (U) and right (R) faces of a full 3×3 cube. A prime denotes a counterclockwise quarter turn viewed from outside that face, and a 2 denotes a half turn. Quarter turns in both directions are always legal. The four rules allow either neither half turn, only U2, only R2, or both as a single command. We report a board’s *depth* under the rule allowing both half turns. We evaluate a prediction under whichever rule was supplied with it.

**Exact supervision.** Let $d_g(s)$ be the fewest legal commands from board $s$ to the solved cube under rule $g$. A first command $a$ is a correct target precisely when $d_g(s\,a)=d_g(s)-1$. We label all such commands and store a complete shortest solution as a witness. Training on the set avoids penalizing a model for choosing a different, equally short route. Predictors receive piece distances and legal moves. The full-board reference distances supply the training targets and final length checks.

| Two-face dataset | Physical boards | Board–rule cases | Purpose |
|:-----------------------------|-------------:|--------------:|:---------------------|
| Original training, depths 7–11 | 19,386 | 77,544 | Train the four-rotation model |
| Route training, starts and intermediate positions | 81,559 | 100,000 | Train four-rotation policies for repeated decisions |
| Original validation / test | 2,423 / 3,150 | 9,692 / 12,600 | Choose settings / evaluate first moves |
| Added training, depths 12–15 | 18,000 + 36,000 | 216,000 | Train the two six-piece versions |
| Deeper validation / development test | 1,600 / 1,200 | 6,400 / 4,800 | Select settings / check transfer |
| Final confirmation, depths 12–14 | 1,950 | 7,800 | Evaluate harder decisions and full solves |

The confirmation set has 650 boards at each depth. No equivalent board under face swap or direction reversal occurs across confirmation and any other split. The original opening-move study had some symmetry overlap. For route training we removed all evaluation and validation start orbits. Both evaluation panels had been examined previously. Confidence intervals resample physical boards with their four rules. Independent sticker search checked 96 sampled distances on each harder evaluation panel. [Data generation and split audit](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/restricted_drill/performance/data/README.md)

**Human supervision.** For the six-face coach we replayed 10,089 community reconstructions from 418 people. We trained on 4,505 solves (283,146 actions), tuned on 1,453, tested on 1,764 and reserved 2,367 for the style evaluator. Athletes and rotation-equivalent starting boards stay in one split. Competition records supply scrambles. Reconstructions supply the turns people took. [Human data and attribution](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/data/README.md)

The PyTorch Geometric loader exposes each decision as 54 sticker nodes with six color and 54 position indicators. [Dataset implementation](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/data/pyg_dataset.py)

```python
from data.pyg_dataset import CubeTrajectoryDataset
turn = CubeTrajectoryDataset("data", source="human", split="test")[0]
assert turn.x.shape == (54, 60) and turn.y.numel() == 1
```

\newpage

## 3. The Four-Macro Move-Tree Graph Neural Network

**Construct the move tree.** A *macro* is a net quarter, half or inverse quarter rotation on one face. After U, U2 or U', the next macro must turn R. Every first rotation has three continuations on the other face. The four levels have 6, 18, 54 and 162 nodes. Each node denotes a move prefix, even if another prefix reaches the same board. Its incoming cost $c_v$ is one or two commands under the rule. Alternating faces makes the tree small enough to examine at every decision.

![Two candidate first turns and their next rotations. A child sends information toward the earlier choice.](figures/move_tree.png){width=57%}

**Encode a node.** Let $C_v,E_v$ be the exact distances for the active corners alone and edges alone. Set $H_v=\max(C_v,E_v)+0.2\min(C_v,E_v)$. Here a subscript names a move-tree node. A leaf has value $V_v=H_v$. An internal node takes the larger of $H_v$ and the cheapest child continuation $\min_u(c_u+V_u)$, with $V_v=0$ at the goal. A first rotation starts with cost estimate $B_v=c_v+V_v+0.1H_v$. This is a fixed scoring rule. Each node's learned 24-number vector adds an embedding of the ordered pair $(C_v,E_v)$ to a linear projection of seven scaled features comprising the two distances, incoming cost, backed-up value, and the maximum, minimum and difference of the distances.

**Learn a correction.** Work from depth four up to depth one. Concatenate the parent vector, the mean and coordinatewise maximum of its three child vectors, and its scaled $V_v$. A dense network maps these 73 numbers through 48 hidden units to a 24-number update added to the parent. Each level has its own weights, shared across parents. The first-rotation head maps 36 inputs through 48 units to one correction to $B_v$. Its 12 context inputs describe the base score (absolute and relative to the best and mean), the move rule and the rotation identity. The cheapest compatible macro determines each command's cost. For example, when U2 costs two commands, both U and U' can start it. The command with the lowest estimated cost wins.

This PyTorch Geometric example implements the two child reductions. The training code groups consecutive triples into the same neighborhoods. [Graph and perceptron implementation](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/restricted_drill/performance/macro/train_macro.py)

```python
from torch_geometric.utils import scatter
def pool_children(children, parent_index):
    return [scatter(children, parent_index, dim=0, reduce=op)
            for op in ("mean", "max")]
```

**Two training runs, one architecture.** The graph and perceptron use SiLU nonlinearities and layer normalization. Both use cross-entropy with equal target weight on every shortest first move. The original run used 77,544 starting decisions, 12 epochs and a smooth L1 penalty (weight 0.14) on the mean predicted cost of optimal actions. The route-trained model used 100,000 distinct board–rule examples from training starts and intermediate positions and a smooth L1 penalty (weight 0.45) toward $1+d_g(sa)$ for *every* legal action $a$, including mistakes. Graph and perceptron shared the seed, 14 epochs, 3,654 AdamW updates and checkpoint selection by mean action cross-entropy over the two validation panels. [Route training](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/restricted_drill/performance/route_policy/train.py)

\newpage

## 4. Does the move tree help finish the scramble?

**Action-Shared Multilayer Perceptron.** For each first rotation it reads its 40 positions in fixed order. Each supplies $C,E,c,V$ from page 3. Adding the same 12 context inputs gives 172 numbers. One network shared across the six rotations maps $172\to144\to96\to1$ and corrects the same base cost. It has 39,218 parameters and the graph has 30,314. The **rewired graph** has the graph’s architecture and training. At every aggregation level, it circularly shifts the three child columns across parents by 1, 5 and 7 positions. This preserves node values, degrees and the original fixed heuristic.

**Histogram Gradient Boosting.** A binary classifier scores “starts a shortest solution” for each legal command. Its 236 inputs include ordered branch distances, level summaries, candidate/rule indicators and fixed lookahead scores. An extra block describes the half-turn branch when two quarter turns can realize it. Among classifiers and cost regressors, validation selected the classifier with a 95-leaf limit. All candidates used 160 rounds and learning rate 0.12. Training supplied 499,281 legal candidates. The original opening-move classifier had a 39-leaf limit. [Branch features](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/restricted_drill/performance/macro/classical.py) · [Route classifier](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/restricted_drill/performance/route_policy/boost.py)

**Classical Four- and Six-Rotation Lookahead Rules.** Both use the page 3 backup with $H=\max(C,E)$. Four rotations score $c+V+0.2H$ over 240 positions. Six score $c+V$ over 2,184. Both pick the lowest-cost legal command. Each policy commits to one move, stops at a repeat or 24 commands and can finish via the same four-command exact table. Every returned path is replayed on 54 stickers and checked against the exact length.

| Method using separate corner and edge tables | Shortest, depth 7–11 (12,600) | Shortest, depth 12–14 (7,800) |
|:--------------------------------------|------------:|-----------:|
| Four-Macro Move-Tree Graph Neural Network | **8,644** | **319** |
| Action-Shared Multilayer Perceptron | 7,616 | 262 |
| Histogram Gradient Boosting | 7,410 | 215 |
| Rewired graph | 6,650 | 144 |
| Classical four-rotation rule | 6,444 | 141 |
| Classical six-rotation rule | 9,160 | 320 |
| Iterative Deepening A-Star Search, 240 positions per case | 10,379 | 393 |
| Same search, graph’s total allowance per case | 12,403 | 3,034 |

**Iterative Deepening A-Star Search** tries alternative paths at depth limits 4 through 24. It discards a branch when $\max(C,E)$ exceeds its remaining allowance in commands and checks the exact endgame on surviving positions. It receives either 240 pairs of piece-distance lookups *per case* or $\max(1,240n)$, where $n$ is the graph’s number of recommendations on that case. This matches a lookup allowance. Wall-clock costs can differ. [Search implementation](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/restricted_drill/performance/route_policy/budget_search.cpp)

The graph returned **8,898 complete solutions**, including **8,644 shortest**, on the moderate panel. Its shortest-route advantage in percentage points was **8.16** over the perceptron (95% paired interval 7.23–9.13), **9.79** over boosting (8.92–10.69), **15.83** over rewiring (14.81–16.85) and **17.46** over four-rotation classical lookahead (16.38–18.58). Only one route-training seed was tested. The original graph chose a shortest opening on 79.13% of cases but completed only 628 shortest routes. After route training, opening accuracy fell to 76.83%, while shortest finishes rose to 8,644. Sampling, targets and schedule changed together. [Full sequence records and intervals](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/restricted_drill/performance/route_policy/README.md)

\newpage

## 5. The Six-Piece Pattern-Distance Graph Neural Network

**Why change the input?** On the deeper panel the four-rotation graph finished only 319 of 7,800 cases at shortest length. We gave the next model distances that capture interactions between corners and edges, shortened the lookahead to two commands and trained it on deeper boards.

**Construct the graph and its features.** For each of 16 groups of three corners and three edges, breadth-first search from the goal stores the exact distance for that group under each rule (43,545,600 one-byte entries in total). We query the tables on the original board, after swapping U/R, after reversing both turn directions and after both operations, transforming the rule and actions with the board. At each position $x$ has 34 entries comprising the 16 pattern maxima and 16 means across views, plus the two component distances. Each first-command position is a parent. Each permissible second command except the immediate inverse yields a child. With all six commands available this gives six parents and 30 child occurrences.

**Encode and send one message.** Write $p$ for the parent. Let $H=\max(x)$ and let $M$ be the mean of the 16 view means and the two component distances. A shared dense encoder maps $[0.3(x-H),H/10,M/10]$ through widths $36\to64\to64$. Write $v_j$ for a child embedding and $h_j=H_j+0.1M_j$ for its fixed estimate. A $64\to32\to1$ head learns an adjustment to give energy $e_j=h_j+f(v_j)$. A softmax over $-2e_j$ across legal children gives weights $w_j$. Lower-energy continuations contribute more. The parent receives the weighted mean embedding, the ordinary mean embedding and $E=\sum_j w_j e_j$.

**Score a first command.** The parent embedding, both pooled vectors, $E/10$ and $(E-h_{p})/3$ form 194 inputs. A $194\to128\to64$ network and scalar head add a correction to $-2\max(h_{p},1.5+\min_j h_j)$. The highest legal score wins. A parallel 32-class head predicts remaining distance. For a training board at distance $d$, the permitted class is $d-1$ after an optimal turn, or either $d$ or $d+1$ after any other legal turn. We add 0.25 times the negative log probability of the permitted set to the uniform optimal-action cross-entropy. The scaled networks trained on 293,544 decisions for 18 epochs (6,894 AdamW updates). Hard validation counted twice as much as moderate validation in checkpoint selection. [Encoder and heads](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/restricted_drill/performance/mixed/depth_model.py) · [Scaled training](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/restricted_drill/performance/cloud/depth_run_scaled.py)

**Controls for this model.** Each comparator uses the same underlying pattern tables.

- The **six-piece action-shared perceptron** concatenates the parent and six ordered second-command slots, zero-filling invalid slots. A shared $252\to112\to112$ network feeds the same action and distance heads, base score and loss (44,945 parameters versus 44,386 for the graph).
- The **rewired six-piece graph** shifts the source parent of the six child columns by $[1,2,3,4,5,2]$ modulo six. The embeddings, energies and legality masks move together. The parent and fixed base score stay in place. The network is retrained.
- **Six-piece histogram gradient boosting** fits a binary optimal-action classifier on 1,467,720 legal candidates. Its 144 inputs combine the 34 first-position features, per-feature minima and means across second slots and 42 bound/rank summaries. The selected 200-round classifier used a 95-leaf limit. Its final score was 0.5 times the logit after clipping to $[-15,15]$. [Scaled trees](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/restricted_drill/performance/evaluation/scaled_boost.py)
- The **Six-Piece Classical Pattern-Distance Ranker** uses all 66 raw readings (64 pattern + 2 component). It sets $q=\max+0.1\,\mathrm{mean}$ over those readings and minimizes $\max(q_{p},1.5+\min_j q_j)$. The neural heuristic above averages 18 summaries. [Classical ranker](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/restricted_drill/performance/mixed/classical_live.py)

\newpage

## 6. From a move recommendation to a complete solve

**One attempt.** Apply the highest-ranked legal command until the goal, a repeat or the 24-command limit. Every arm has the same exact four-command endgame. **Two attempts.** Also solve the inverse board, formed by reversing the scramble and inverting each turn. Reverse and invert its returned path to get a solution for the original board. Keep the shorter success. Both attempts use the same decision rule. We verify every sticker and compare the path length with the exact minimum. [Two-attempt evaluator and per-scramble records](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/restricted_drill/performance/solutions/README.md)

| Method on 7,800 confirmation cases | Shortest first move | Shortest, one attempt | Shortest, two attempts | Any solve, two attempts |
|:---------------------------|---------:|---------:|---------:|---------:|
| Six-piece graph | **91.06%** | **6,907** | **7,317** | **7,575** |
| Shared perceptron | 91.04% | 6,894 | 7,303 | 7,555 |
| Histogram gradient boosting | 91.00% | 6,879 | 7,297 | 7,566 |
| Rewired six-piece graph | 89.82% | 6,757 | 7,200 | 7,552 |
| Classical six-piece rule | 89.23% | 6,744 | 7,209 | 7,547 |

The graph produced **108 more shortest solves** than the classical rule in two attempts (1.38 percentage points, 95% paired interval 0.87–1.90). It produced 117 more than the rewired graph (1.50 points, 1.01–1.99). The corresponding leads over the perceptron and boosting were 14 and 20 cases. Both intervals include zero. The 7,575 verified returns include 7,317 shortest routes and 258 longer ones. For 225 cases neither attempt returned a solution.

**Data, depth and search.** Increasing six-piece training from 149,544 to 293,544 decisions added 30 shortest two-attempt solves (0.38 points, 95% interval 0.05–0.72). The seed, sampling mix and epochs changed too. At depths 12, 13 and 14, scaled graph first-move accuracy was 97.69%, 92.35% and 83.15%. The classical two-command rule scored 97.19%, 90.69% and 79.81%. At depth 14 the perceptron reached 83.46%. [Results by depth](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/restricted_drill/performance/evaluation/results/scale_summary.json)

**Two stronger search controls.** The three-command classical rule backs up the best legal third move through the second and first moves using the same pattern tables. It reached 94.63% first-move accuracy overall. A separate best-first search could expand 32 positions. Validation selected zero weight on cumulative policy cost in the primary priority for both the earlier six-piece graph and classical policy. Both therefore ordered nodes by path length plus the same classical estimate. Their policy costs broke ties, yielding 7,745 and 7,742 shortest solutions respectively. [Three-command backup](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/restricted_drill/performance/mixed/extra_ply.py) · [Search and tie-breaking](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/restricted_drill/performance/solutions/anytime.py)

**A verified 12-command solve.** With both half turns enabled, the scramble is `R U R2 U2 R U' R' U R2 U2 R' U2`. The graph returned `U2 R U2 R2 U' R U R' U2 R2 U' R'`. The complete sequence ties the exact minimum of 12.

![A complete graph-guided rollout. The middle view shows the state after the first six commands.](figures/verified_full_cube.png){width=64%}

\newpage

## 7. Learning human moves on the physical piece graph

**The prediction target changes.** Predict one recorded action among 18 face turns and nine grip rotations. Seven stage labels cover the cross, four successive pair insertions, last-layer orientation and last-layer permutation.

**Corner–Edge Pair Graph Neural Network.** The 8 corner and 12 edge slots form 24 adjacent pairs. A node uses learned embeddings of its slot and ordered colors, three one-hot sticker colors relative to the centers, and three home-color matches. An edge slot repeats its last sticker. A shared layer maps two width-24 nodes and four bits (two shared-face color matches and two piece-home indicators) to a width-24 pair message. Each node averages its incident messages and adds a learned update.

![One corner and its three edge neighbors. Colors and matches change after each turn.](figures/physical_pairs.png){width=65%}

**Readout and supervision.** Flatten the 20 updated nodes and 24 pair vectors in fixed slot order. Append the six center colors and last two actions as one-hot indicators. Dense layers of widths 256 and 160 feed heads for 27 actions, seven stages and remaining actions. The action head adds a two-action count prior. The loss sums action cross-entropy, 0.5 times stage cross-entropy and $0.5((r-\hat r)/30)^2$ for remaining actions $r$. Two trained members mix their probabilities 45/55. The **rewired** control moves each edge endpoint to a nonneighbor, recomputes pair features and preserves node degrees. Retrained members mix 50/50. [Graph and ensemble](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/model/cubie_policy.py) · [Training loss](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/model/train.py)

**Three ways to use history.** The **frequency model** counts next actions after suffixes of lengths 1–10, smoothing each with 40 pseudocounts from the shorter suffix. The **temporal perceptron** embeds ten padded actions in 24 dimensions each and maps $240\to192\to128$. It predicts one general and seven stage-specific move distributions, with cross-entropy on the recorded move in the general and true-stage heads. At inference the board model’s predicted stage probabilities mix the seven heads. Let $b,c_{10},c_2,t,m$ denote log probabilities from the board model, the two suffix counts, the general temporal head and its stage mixture. The final distribution is a softmax of a validation-fitted weighted sum of $b$, $c_{10}-c_2$, $t-c_2$ and $m-t$. **Piece-feature boosted trees** replace the graph with depth-five XGBoost on 328 sticker, piece, pair and short-history features (200 rounds for move and stage). They use the same temporal network with their own fitted weights. [Mixture weights](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/temporal_policy/results/settings.json) · [History and combination](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/temporal_policy/context_policy.py) · [Piece-feature trees](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/model/train_cubie_tree.py)

| Next-action predictor | Accuracy on 108,566 held-out human actions |
|:----------------------------------------------|------:|
| Frequency of moves after up to ten past actions | 51.11% |
| Piece-feature boosted trees with the temporal network | 72.02% |
| Rewired piece graph with the temporal network | 74.91% |
| Physical piece graph with the temporal network | **75.29%** |

Across 65 unseen cubers, the graph gained **3.27 points** over trees (95% athlete-resampled interval 2.71–3.51) and **0.38** over rewiring (0.18–0.55). On 66,671 directly recorded turns from unseen boards, graph and trees reached 74.47% and 70.17%. [Evaluation and subsets](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/temporal_policy/README.md)

\newpage

## 8. From a human-move model to a six-face practice plan

**What generates a plan?** From six possible cross colors, exact cross search and stage routines propose legal continuations. After each stage the beam keeps the three lowest-scoring partial plans. If $L$ is face-turn count, the score is $0.5$ times mean move surprisal in the chosen grip, plus $0.5$ times mean face-turn surprisal in the original grip, plus $0.005L$. Surprisal is negative log probability. The first term comes from a page 7 predictor. The second uses counts conditioned on up to four previous face turns. The **rule-based stage solver** chooses a cross color by a deterministic hash of the scramble and follows the first valid stage proposal. [Beam implementation](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/temporal_planner/beam.py) · [Scoring function](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/search_extension/frame_prior.py)

| Planner on 240 official scrambles | Complete solves | Mean face turns | Mean style score |
|:---------------------------------------------|------:|-------:|------:|
| Physical piece graph plus history | 240 | 63.39 | −1.510 |
| Rewired piece graph plus history | 240 | 62.88 | −1.512 |
| Stage search with the same-history trees | 240 | 64.00 | −1.508 |
| Stage search with move frequencies | 240 | 65.07 | −1.539 |
| Rule-based stage solver | 240 | 65.78 | −1.823 |

**Independent style evaluator.** A separate 54-sticker graph has two width-16 message layers, with separate neighbor averages for adjacent stickers on one face and stickers on the same piece. Six face means, a global maximum and the last two face turns feed a 64-unit head predicting 18 turns. It learned from 2,330 solves by 41 other cubers. The reported score averages log probability per turn after undoing grip changes and merging consecutive turns on the same face. Only evaluation uses this model. The physical graph used 1.68 fewer turns than frequency search (95% interval 0.89–2.45 fewer). Its differences from trees and from rewiring were inconclusive. All its plans fit in eight instructions. Median time was 0.12 seconds warm and 1.74 seconds across 12 fresh starts. [Evaluator](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/assessment/human_judge.py) · [Paired planner results](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/temporal_planner/guided/summary.json)

**One complete plan.** Beijing Summer 2018 final, group B, scramble 2, with D down. The scramble is `U' F D R F' B2 R' F L2 U' B R' D2 R2 U2 B2 R U2 L`. Read down the table for all 48 turns in one grip.

| Named stage | Returned face turns in the original grip |
|:---------------------|:------------------------------------------------------|
| Make the bottom cross | `U R D F' D'` |
| Insert back-right pair | `F U F' B U B' U R' U' R` |
| Insert front-left pair | `U' F U F'` |
| Insert front-right pair | `U L U L' U' F' U' F` |
| Insert back-left pair | `L2 U2 L' U' L U' L2` |
| Orient the last layer | `U' L' U' L U' L' U L U L F' L' F` |
| Align the final layer | `U2` |

**Kociemba’s Two-Phase Algorithm** first orients all pieces and places the four middle-slice edges in their slice. It then solves the remaining permutations using upper/lower turns and side-face half turns. It averaged 20.8 turns. **DeepCubeA** uses a pretrained distance network with 54 one-hot sticker colors (324 inputs), dense widths 5,000 and 1,000, four width-1,000 residual blocks and one scalar output $h$. Our bounded search prioritizes $h+0.05g$, where $g$ is the path cost, in batches of eight. With 1.8 CPU seconds per start it solved 124/240, averaging 34.6 face turns among successes. [Kociemba’s method](https://kociemba.org/math/twophase.htm) · [DeepCubeA run](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/assessment/deepcube/run.py) · [Complete plans](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/temporal_planner/guided/physical.jsonl)

**Conclusion.** Legal move-tree edges improved single-attempt decisions most on moderate drills. Backtracking found more shortest routes using the same piece tables. Physical edges helped imitate people, while final plan lengths depended heavily on the stage search. [Code and solutions](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/restricted_drill/performance/README.md) · [Three-page summary](https://github.com/props-fd/arbCube/blob/b1a7782614f79ac2dbd5eba454d0fc38899dff9d/experiments/human_style_planner/report/summary.pdf)
