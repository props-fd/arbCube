---
title: "Learning to plan a human-style Rubik’s Cube solve"
subtitle: "CS224W · Type 1 real-world application · Preliminary academic report"
date: "December 8, 2026"
fontsize: 10pt
geometry: [letterpaper, "margin=0.78in"]
colorlinks: true
linkcolor: teal
urlcolor: teal
header-includes:
  - \usepackage{float}
  - \floatplacement{figure}{H}
  - |
    \makeatletter
    \renewcommand{\maketitle}{\noindent{\LARGE\bfseries\@title\par}\vspace{4pt}{\small\@date\par}\vspace{7pt}}
    \makeatother
  - \setlength{\textfloatsep}{6pt}
  - \setlength{\intextsep}{6pt}
---

## Abstract

A cube coach needs to suggest moves that work together all the way to the solved cube. We studied a full Rubik’s Cube on which a player turns two adjacent faces. Four practice rules change which half turns count as a single move. The **Four-Macro Move-Tree Graph Neural Network** looks ahead four face rotations and learns which continuations make a move promising. It chose a move on a shortest solution **79.13%** of the time, compared with **74.16%** for **Histogram Gradient Boosting** and **76.59%** for the **Action-Shared Multilayer Perceptron** using the same observations. On harder cubes, the **Six-Piece Pattern-Distance Graph Neural Network** combined estimates for small groups of corners and edges. After training on 293,544 examples, it tried solving each position from two directions and kept the shorter solution. It returned a shortest complete solution in **7,317 of 7,800 trials**, compared with **7,209** for the **Six-Piece Classical Pattern-Distance Ranker** with the same two attempts and the same tables. We checked every returned solution on all 54 stickers. In a separate test of the original practice application, the six-face planner completed all 240 competition scrambles in at most eight instructions.

## Can a graph coach a complete two-face solve?

**Problem.** A physical board is supplied with one of four reversible command sets. U, U', R and R' are always available. Either, both, or neither face may also turn 180 degrees in one command. A first move is correct if at least one shortest full solution begins with it. A full attempt is successful if its output solves all 54 stickers. A shortest success also has to equal the exact minimum number of legal commands. These experiments use synthetic, exactly labeled two-face drills on a full 3×3 cube. The later six-face experiments evaluate human-style openings and complete plans on competition scrambles.

**Data.** The original training split provides 77,544 decisions on 19,386 boards at unrestricted distances 7–11. We generated 18,000 additional training boards at distances 12–15, bringing the combined curriculum to **149,544 distinct board–rule pairs**. An initial 1,200-board harder set informed that extension. The final confirmation uses **1,950 further boards** at distances 12, 13 and 14, each under all four rules. Each confirmation board belongs to a different symmetry class, absent from every training, validation and earlier test set. Checkpoints were selected on validation data. Separate exact search certified the evaluation targets, and we replayed all 235,000 new reference sequences across both training rounds and the new evaluation panels. Paired intervals resample entire boards, keeping their four rules together.

**Two graph designs.** The **Four-Macro Move-Tree Graph Neural Network** combines consecutive turns of one face into a single rotation and then alternates faces. A half turn costs two commands when the practice rule requires it. Each node observes exact distances for the corners and the edges separately. Learned messages flow from children to parents over four levels, using 240 projected positions per board–rule decision. The **Six-Piece Pattern-Distance Graph Neural Network** looks two commands ahead. Each reached board is measured with 16 tables, each tracking three corners and three edges. It queries the same tables in four symmetry-related views. A candidate move receives a weighted message from the continuations that can actually follow it. A distance-prediction loss supplies additional supervision during training.

| Method within each column | Four-turn graph inputs, depths 7–11 | Six-piece graph inputs, depths 12–14 |
|---|---:|---:|
| Classical Pattern-Distance Ranker | 63.65% | 89.23% |
| Histogram Gradient Boosting | 74.16% | 90.50% |
| Action-Shared Multilayer Perceptron | 76.59% | 90.60% |
| Rewired Move-Tree Graph Neural Network | 68.60% | 89.58% |
| Move-Tree Graph Neural Network | 79.13% | 91.13% |

The first column has 12,600 decisions. The second has 7,800 decisions on the independent confirmation boards. Every method within a column sees the same underlying pattern-distance observations and legal futures. For the four-turn task, the graph gains **4.98 points (95% interval 4.11 to 5.85)** over boosted trees and **2.55 points (95% interval 1.72 to 3.39)** over the shared perceptron. Changing which parents receive each child’s message costs **10.54 points (95% interval 9.60 to 11.47)**. This control preserves the number of parameters and the classical lower-bound calculation. Some original test boards have a symmetry-equivalent training or validation board. On the 1,651 boards free of that overlap, four-rotation graph accuracy was 68.31% and shared perceptron accuracy was 65.82%. On the harder confirmation task, the six-piece graph gains **1.90 points (95% interval 1.33 to 2.50)** over the tuned six-piece classical rule.

![First-command accuracy under two matched information budgets. Each graph and its controls see the same inputs within a panel. The horizontal scales differ.](figures/performance_comparison.png){width=98%}

### From first commands to complete solutions

The policy repeatedly takes its highest-ranked legal move. A four-command endgame table supplies an exact suffix when the remaining position is close enough. The attempt terminates on a repeated board or at 24 commands. An additional deployment runs the same policy from the board and from its group inverse, transforms the second solution back, and returns the shorter successful sequence. Both deployments give the same operations to each competitor. Training and evaluation can use a full-state distance oracle. The live planner uses only the projected tables, legal turns, and small endgame.

| Method | One attempt, solved | One attempt, shortest | Two attempts, shortest |
|---|---:|---:|---:|
| Six-piece classical rule | 7,143 | 6,744 | 7,209 |
| Six-piece gradient boosting | 7,174 | 6,831 | 7,262 |
| Six-piece shared perceptron | 7,142 | 6,846 | 7,252 |
| Six-piece rewired graph | 7,155 | 6,749 | 7,190 |
| Six-piece graph | 7,237 | 6,900 | 7,287 |

All counts are out of 7,800. With one attempt, the six-piece graph produced **156 additional shortest solutions** over the classical rule. The paired gain was **2.00 percentage points** (95% interval 1.37 to 2.63). It also solved 94 additional boards within the command limit. The graph also produced 54 more shortest complete solutions than the shared perceptron (0.69 points, 95% interval 0.21 to 1.18) and 151 more than its rewired counterpart (1.94 points, 1.38 to 2.50). With two attempts, the graph yields 7,287 shortest solutions and the two-ply classical rule yields 7,209 (1.00 point, 0.49 to 1.51). At a larger budget of 32 priority-queue expansions, classical search reaches 7,742 shortest solutions and graph guidance reaches 7,745. The archives contain the scramble, rule, solver’s full move sequence, exact shortest reference and sticker replay for each case.

**One full replay.** With both half turns enabled, the input scramble is `R U R2 U2 R U' R' U R2 U2 R' U2`. The graph returns `U2 R U2 R2 U' R U R' U2 R2 U' R'`. All 12 commands are legal, and the exact reference distance is 12.

![A full solution from the independent confirmation set. The middle view is the state after the first six recommended commands.](figures/verified_full_cube.png){width=80%}

**What changes with more resources?** A four-turn classical rule obtains 63.65%. Increasing it to six future rotations raises its accuracy to 77.79%. The four-turn graph reaches 79.13%, a 1.35-point gain over six-rotation classical search (95% paired interval 0.35 to 2.39). Extending the frozen graph by two additional rotations reached 80.91% on this test panel. We report this as a search-depth sensitivity because validation cross-entropy selected four rotations. Increasing classical memory also helps. The four-piece table bank uses 725,760 distance entries and the six-piece bank uses 43,545,600. These counts exclude the common single-component tables, transition indexes and runtime. Four symmetry views reuse the same stored distances and require additional lookups. On the easier set, both the six-piece graph and the classical six-piece rule reached 100%. The harder boards provide headroom to distinguish them. On the independent confirmation set, giving the six-piece classical rule one extra turn of lookahead raises first-command accuracy to 94.63%. In a warm CPU measurement of 64 decisions per batch, the two-turn classical rule took 0.055 ms per decision, the two-turn graph took 0.138 ms and the three-turn classical rule took 0.248 ms, excluding the common root setup. A sufficiently large exact full-state search can solve the full task optimally. The comparisons here specify the search and memory available to each predictor.

**Relation to earlier work.** Korf introduced the use of pattern databases for optimal Rubik’s Cube search. DeepCubeA learned a value function for cube search. This study combines classical pattern distances with learned messages along legal move sequences, changes the cost of turns while holding the board fixed, and measures the contribution of those messages with rewired and same-input controls. The two-face drill has exact reference solutions and lets us measure the value of graph structure under specified compute budgets. Transfer to general six-face scrambles and human move preferences requires separate evaluation. [Korf, 1997](https://cdn.aaai.org/AAAI/1997/AAAI97-109.pdf) · [Agostinelli and colleagues, 2019](https://www.nature.com/articles/s42256-019-0070-z)

### Does a larger training set improve the six-piece graph?

We generated another 36,000 boards at distances 12–15. We excluded all earlier training, validation and evaluation boards, including their symmetry-equivalent positions. Each board contributes four decisions. This brings training from **149,544 to 293,544 distinct board–rule decisions** (73,386 physical boards). Each epoch of the final run visits every training decision once. The graph, shared perceptron, and rewired graph trained on a Google Cloud Tesla T4 with the same inputs, 18 epochs and seed. The same-input classical classifier was refit on all labels. The original six-piece run used 14 epochs, a different seed, and balanced the near and far distributions. The comparison therefore measures the combined training change.

| Model | Original 7–11 | Development 12–14 | Confirmation 12–14 |
|---|---:|---:|---:|
| Classical two-turn rule | 100.00% | 90.10% | 89.23% |
| Histogram Gradient Boosting | 100.00% | 91.58% | 91.00% |
| Action-Shared Multilayer Perceptron | 100.00% | 91.65% | 91.04% |
| Rewired Six-Piece Pattern-Distance Graph Neural Network | 100.00% | 90.19% | 89.82% |
| Six-Piece Pattern-Distance Graph Neural Network | 100.00% | 92.21% | 91.06% |

On the independent confirmation panel the enlarged graph chose 7,103/7,800 shortest first commands. The original six-piece graph reached 91.13%. The paired difference for the enlarged graph is **-0.06 [-0.40, +0.26] percentage points**. Relative to the enlarged shared perceptron the difference is **+0.03 [-0.40, +0.45]**. Against the refitted boosted classifier it is **+0.06 [-0.38, +0.54]**. At unrestricted depths 12, 13 and 14 the enlarged graph reached 97.69%, 92.35%, 83.15%, respectively. The classical two-turn rule reached 97.19%, 90.69%, 79.81%.

| Method | One, solved | One, shortest | Two, solved | Two, shortest |
|---|---:|---:|---:|---:|
| Six-piece classical rule | 7,143 | 6,744 | 7,547 | 7,209 |
| Six-piece boosted trees (293,544 training decisions) | 7,222 | 6,879 | 7,566 | 7,297 |
| Action-shared perceptron | 7,219 | 6,894 | 7,555 | 7,303 |
| Rewired six-piece graph | 7,137 | 6,757 | 7,552 | 7,200 |
| Six-piece graph | 7,256 | 6,907 | 7,575 | 7,317 |

All counts are out of 7,800 complete attempts per method and deployment. One trajectory gives **163 additional shortest solutions** over the two-turn classical rule. Two trajectories yield **7,317 shortest solutions** and 7,575 verified solutions of any length. The paired graph gains in shortest full solutions for one trajectory, in percentage points with 95% board intervals, are classical rule +2.09 [+1.49, +2.68], shared perceptron +0.17 [-0.29, +0.62], rewired graph +1.92 [+1.36, +2.50], boosted trees +0.36 [-0.15, +0.87].

The enlarged graph found **30 more shortest full solutions with two attempts** than its predecessor (0.38 [0.05, 0.72] points). Its gain in this deployment over the classical rule was **1.38 [0.87, 1.90]**. The gains over the enlarged shared perceptron (0.18 [-0.26, 0.60]) and boosted trees (0.26 [-0.21, 0.71]) have intervals that cross zero. Scaling brought all three learned policies close together on the harder task. The four-rotation task above gives clearer evidence that routing messages along the legal move tree improves on both learned baselines.

For the performance ensemble, both the graph and non-graph alternatives had their weights and calibration set on validation data alone. The graph mixture scored 91.10%, the perceptron mixture 91.08%, and the classical mixture 90.58% on first commands. These figures describe prediction ensembles. Complete-solution figures above are from the individually deployed policies.


## When does the move graph add information?

Imagine a drill that allows turns of only the upper and right faces. On one attempt a half turn of either face counts as one command. On the next, right-face half turns require two quarter-turn commands. The same board can now require a different best first command. The shortest full solution length changed on **3,012 of the 3,150 test boards** between the quarter-turn-only rule and the rule allowing both half turns. This task tests whether a network can use the connections between legal futures when the command set changes.

For each board and rule the model receives exact distances for the corner component and edge component separately. Every comparator sees both distances after the same legal first and second commands. A first-command node receives messages from just those second commands reachable through it. The network combines the mean and maximum child messages to update the first-command representation, then sends the new parent representation back to its children. The classical rule combines admissible component distances with two-step lookahead. The tree ensemble and perceptrons can learn from the same labeled examples. One stronger perceptron shares a scoring function across first moves and receives their complete, grouped child observations.

| Method | Correct of 12,600 | Accuracy |
|----------------------------------------|----------------:|----------------:|
| Two-Turn Classical Pattern-Distance Ranker | 6,655 | 52.82% |
| Full-data linear classical ranker | 7,159 | 56.82% |
| Histogram Gradient Boosting | 7,399 | 58.72% |
| Flat Multilayer Perceptron | 7,394 | 58.68% |
| Action-Shared Multilayer Perceptron | 7,421 | 58.90% |
| Rewired move-tree graph | 7,148 | 56.73% |
| **Legal Move-Tree Graph Neural Network** | **7,589** | **60.23%** |

The graph made **934 additional correct recommendations** over the tuned classical rule and **168** over the shared perceptron. All four versions of a board remain together in training, validation, testing and uncertainty calculations. Test accuracy asks whether the chosen command can start *any* shortest solution for the full cube. Exact full-board search provides the labels.

\newpage

## What separates a useful connection from an extra parameter?

The physical graph and its rewired control use the same learned functions. In the control, child messages are routed to different parents. First-command identities and the classical prior are preserved, while the number of legal children of a given parent may change. The graph gained **3.50 percentage points** (paired 95% interval 2.63–4.38). It also gained **1.51 points** over boosted trees (0.75–2.27) and **1.33 points** over the action-shared perceptron (0.65–1.99). Refitting the models from three independent starting seeds gave graph advantages of 1.33, 1.40 and 1.39 points over the shared perceptron. The graph has 29,041 learned parameters. The shared perceptron has 30,721.

![The same held-out boards appear under every rule. The left panel shows how accuracy changes when either face can turn 180 degrees in one command. The right panel shows the graph’s gain over matched alternatives, with 95% intervals that resample whole boards.](figures/route_effect.png){width=95%}

**Evaluation scope.** We generated 19,386 training boards, 2,423 validation boards and 3,150 test boards. Each supplies four legal-command variants, for 77,544 training decisions. Unrestricted depths span 7–11 commands and restricted depths extend to 13. An independent sticker-level search checked 4,897 shallow distances and 1,692 optimal action sets. Exact reverse search over this finite drill can answer perfectly if its full table is available. The prediction experiment compares how well each method generalizes from two smaller component tables and two turns of lookahead.

A stricter test excludes boards related to a training or validation board by exchanging the two faces or reversing both turn directions. On the remaining **1,651** boards, accuracy fell to 49.92% for the graph, 48.85% for the action-shared perceptron and 47.99% for boosted trees. The paired advantage over the perceptron was 1.08 points (0.09–2.05) and over the trees 1.94 points (0.77–3.11). The graph’s margin over the flat perceptron included zero on this subset.


**Do stronger first choices improve whole solutions?** A beam search that followed only the learned action probabilities returned zero full solutions in its first 256 graph trials. The training starts were seven or more commands from solved, so this policy had little practice finishing. We retained that result and tested a repair. We selected on validation when to hand control to classical search for close positions, and supplied every competing planner with the same exact four-command endgame. We then evaluated 128 additional boards under four rules, for 512 fresh planning cases.

The hybrid graph planner returned **398 shortest complete solutions out of 512**, compared with **381** for the classical planner and **396** for the action-shared perceptron planner. All these sequences solved the full 54-sticker cube on replay. The graph’s paired gain over classical search was **3.32 percentage points** (95% interval 0.98–5.86). Its gain over the shared perceptron was 0.39 points (-1.37 to 2.15). The analogous boosted-tree planner returned 395 shortest solutions, a graph advantage of three cases (0.59 points, interval -1.56 to 2.54). A further control chose just the first move with the graph and handed off immediately. It returned 380 shortest solutions. In a separate A* comparison with sufficient search, all methods found all 128 shortest solutions. That search expanded slightly more positions with the graph. The benefit depends on the planning budget and how the learned ranking is used.

\newpage

## Can graph learning replace some of a lookup table?

For a normal six-face scramble, the practice tool can plan four cross edges and one adjacent corner–edge pair together. Our prior system stored 47,775,744 bytes of exact distances for five-piece groups and achieved 97.52% optimal opening-move accuracy. This time we asked what a model can infer when it can store distances only for individual pieces, pairs and triples. Every candidate move is evaluated with the same tables and the same lookahead. The training and test labels still come from an exact solver for all six target pieces.

Consider two pieces that are each one turn from their target. If they need different turns, solving both can take longer than either individual distance suggests. For each pair, the graph measures how much harder it is to solve jointly than its harder individual piece. It does the same for each triple and its constituent pairs. The **Cubie Interaction Value Graph Neural Network** sends these excess distances to the pieces that participate, combines them with which faces the pieces currently share, and predicts the remaining distance beyond the hardest triple. It trains on **599,999 distinct positions**, including 400,000 new uniform legal configurations. A matched flat value network, a tree ensemble and classical scoring rules operate on the same small exact tables.

The graph has 32,359 parameters, compared with 30,343 for its matched multilayer perceptron. Counting the weights, fixed numerical buffers and all small distance tables gives **424,368 bytes** for the graph and **416,304 bytes** for the perceptron. These sizes count the deployed value scorer and its distance tables. They exclude transition arrays, interpreter memory, search buffers and temporary tensors. The larger five-piece system remains more accurate if its tables fit.


![One-turn rankings using only distances for singles, pairs and triples. The physical graph, pooled encoder, rewired graph and flat network use the same information. The second panel tests new uniformly sampled legal piece placements.](figures/cubie_value.png){width=96%}

**The effect is visible even before looking a second turn ahead.** On 6,492 distinct official scrambles from 4,757 competitions, the graph recommended an optimal opening move **60.30%** of the time. Gradient-boosted regression reached 56.81% and the matched perceptron 55.50%. The graph gained **3.50 points** against the trees (paired 95% interval 2.44–4.53) and **4.81 points** against the perceptron (3.64–5.94). It also gained 1.09 points over the parameter-matched rewiring (0.29–1.88). On 12,000 new uniform legal positions, the graph reached **58.95%**, the trees 55.58%, the perceptron 53.13%, and the rewired graph 58.18%. The extra accuracy attributable to the physical connections is smaller than the difference against the flat perceptron.

Looking two turns ahead raised the graph to **66.67%**, versus **64.16%** for the matched perceptron and **64.45%** for a boosted value estimator with the same lookahead. A hand-designed rule reached 57.52% at two turns and 63.91% when allowed a third turn. On new uniform states, the two-turn graph retained a 2.34-point advantage over the perceptron (1.60–3.11) and a 2.28-point advantage over three-turn classical scoring (1.38–3.19). The wider search and larger five-piece tables from the preceding study provide further gains when resources permit.


**Does the gain accumulate over an entire opening?** In a separate random sample of 1,000 official scrambles the compact two-turn graph reached the six-piece goal within 16 turns on all 1,000, following its own recommendations without backtracking. It completed **456 openings in the provably fewest turns**, versus **265** for the two-turn classical rule (gain 19.10 points, 95% interval 15.83–22.45), **418** for the validation-tuned boosted value estimator (3.80 points, 0.90–6.65), and **436** for the matched perceptron (2.00 points, -0.89 to 4.87). On a separate 240-start benchmark the graph reached 90 shortest openings, versus 56 for the rule, 86 for tuned boosting and 95 for the perceptron. The untuned tree produced 421 and 94 shortest openings on the two panels, respectively. A stronger classical rule given a third turn of lookahead found 475 shortest openings on the 1,000-start panel and finished 993 within the cap. The graph finished all 1,000, and its shortest-opening difference from the deeper rule was -1.90 points (interval -5.25 to 1.49). The result against the two-turn hand-designed rule holds in both panels. The ordering of the learned models is less stable.

The certified version can backtrack. On the same 240-start benchmark it found a shortest opening for every input and continued to solve the full cube on every replay. With identical admissible bounds, the graph searched 366.6 states per opening on average, compared with 432.3 for the perceptron. The completed cubes averaged 55.03 and 54.70 turns, respectively. The guarantee concerns the opening. The common stage planner determines the rest of the solution.

**A test with stronger observations.** We also let every ranker see fifteen four-piece tables and trained an estimator on 1,498,432 labeled successor positions. This experiment helps distinguish the information in good leaf estimates from the way a network combines them. On 3,000 new 24-turn scrambles, a graph-guided greedy policy produced 2,102 shortest openings (70.07%). A rule selecting among those same learned future distances produced 2,117 (70.57%), the sorted shared perceptron 2,092 (69.73%) and boosted trees 2,017 (67.23%). The original rule operating directly on the pattern distances produced 1,863 (62.10%). With accurate estimates of remaining distance, a simple backup can capture most of the benefit. The same rollout using the much larger five-piece tables reached 2,914/3,000 (97.13%) with the previous graph and 2,876/3,000 (95.87%) with the full-data classical linear ranker.


\newpage

## Which improvements carry over to recorded human solves?

Every speedcuber in a secondary transfer test was excluded from training. The models learned to recognize the intended corner–edge insertion on 6,668 up- or down-cross choices and 47,131 labeled human actions. At test time they see the first turn of an insertion on a front, back, left or right cross. The models receive the same coordinates aligned to the candidate pair and the observed grip.

On **1,208 naturally recorded side-cross choices**, the physical graph recognized the correct pair **85.10%** of the time. The direct boosted classifier reached 81.04% (graph gain 4.06 points, 95% athlete interval 1.25–10.67). A stronger classical model that evaluates the same candidate-goal action likelihoods reached 83.86%, the shared perceptron 84.69% and the rewired graph 85.10%. Of the 11 test athletes, one supplied 990 choices. On the other 218 choices the graph and stronger classical method both reached 85.32%. This establishes transfer of the prediction task to new cross colors. It leaves the contribution of physical wiring to this human behavior uncertain.


\newpage

## 1. Can a graph identify a shortest opening?

During inspection, a speedcuber can plan a cross and look for the first corner–edge pair. A move that helps most of the target pieces can still leave one awkward piece. We test whether a network can learn from **which pieces a possible next turn helps together**. For the main test, the four down-cross edges, down-front-right corner and front-right edge are fixed. Given all 18 legal first turns, the model recommends one. It earns one correct answer if an independent exact search can complete this six-piece opening in the fewest possible turns starting with its recommendation. Several first moves can earn credit. Every method gets the same scramble, six lookup tables and two-turn lookahead. Exact search supplies labels in training and checks correctness in testing.

| Method | Official scrambles (6,492) | New uniform positions (12,000) |
|--------------------------------------------------------|-------------:|-------------:|
| Tuned maximum and mean pattern distances | 95.67% | 95.83% |
| Linear Pattern-Distance Ranker, 4,000 calibration states | 96.38% | 96.45% |
| Linear Pattern-Distance Ranker, full training pool | 96.49% | 96.58% |
| Linear ranker with gradient-boosted trees | 96.32% | 96.48% |
| Standard Flat Multilayer Perceptron | 95.56% | 95.67% |
| Move-Shared Multilayer Perceptron | 96.63% | 96.97% |
| Continuation-Shared Multilayer Perceptron | 96.87% | 97.04% |
| **Pattern–Turn Message-Passing Graph Neural Network** | **97.52%** | **97.30%** |

The graph made **161 errors** versus **228** for the classical ranker trained on the same 199,999 positions. This is **29.4% fewer errors**, a gain of **1.03 percentage points** (95% paired interval 0.62–1.47 across 4,757 competitions). On 1,406 openings requiring at least nine turns the gain was **2.63 points** (1.28–3.98). The graph led the continuation-shared perceptron by 0.65 points (0.26–1.04) on official starts and 0.26 points (-0.03 to 0.54) on the independent uniform sample.

\newpage

## 1.1 What the graph learns from a possible second turn

Each lookup table gives the exact remaining distance for five of the six target pieces. Omitting each piece in turn gives six overlapping views. For one candidate first turn, the graph has six **piece-group nodes** and fifteen **continuation nodes**, one per possible second turn on a different face. An edge records whether that second turn makes its piece group closer to solved, leaves its distance unchanged, or moves it farther away. The graph groups messages from turns that have the same effect on a piece group. Each group sends its combined evidence back to the particular continuations that generated it. All 18 first-turn candidates use the same learned scorer. In total, every approach receives 1,728 distance observations per scramble.

Exact search produced 199,999 distinct nonterminal training positions. All optimal first moves share the training target equally. We selected checkpoints by loss on 4,000 validation positions. The chosen graph had 24 hidden channels and 12,505 parameters. The standard flat perceptron had 264,930 parameters. A stronger control applies one shared function across second turns before pooling them. The classical ranker fits 27 summaries of the identical distances. We trained it on the same 199,999 labeled positions as the graph and selected its objective and regularization on validation. The official panel has been examined throughout project development. Paired intervals describe variation across competitions on this panel. The additional uniform sample was generated after selection, excludes all fitting and official positions, and probes a different distribution.

![With training fixed at 288 updates, all methods benefit from more five-piece tables (left). With all six tables and the full training schedule, each point gives the graph’s accuracy advantage over a comparator on the same official scrambles. Bars show 95% intervals from resampling competitions (right).](figures/architecture_search.png){width=98%}

**Which choices mattered?** Moving from four-piece tables to five-piece tables raised the previous two-turn graph’s accuracy from 79.17% to 97.52%. The classical score also rose sharply. Comparing models with identical five-piece inputs isolates a smaller learning gain. With three tables and 288 updates, the graph reached **85.91%**, versus **83.98%** for calibrated classical scoring and **83.36%** for the move-shared perceptron. A continuation-shared perceptron reached 85.46%. With six tables at the same 288 updates, increasing the available training pool from 6,000 to 30,000 to 199,999 positions gave 96.86%, 96.97% and 96.98%. The longer schedule reached 97.52%. Twelve channels gave slightly higher official accuracy than 24, while 24 gave lower validation loss and remained the selected model.

**Does the wiring matter?** We trained a second network with the same 24 channels and the same input tensor. It preserves each piece group’s mix of closer, unchanged and farther moves but scrambles which continuations those messages reach. Accuracy fell from 97.52% to 97.15%, a paired difference of 0.37 points (0.02–0.74). With three tables the drop was 1.00 point (0.45–1.55). On the independent uniform panel, the width-matched rewired graph reached 97.29% against 97.30% for the physical graph. Corrupting the already trained model’s messages also lowered its score. This second intervention measures the model’s reliance on its learned wiring.

\newpage

## A worked example from a competition scramble

At the Uzbekistan Big Cubes Spring 2019 competition, the scramble recorded as `wca-1146887` needs nine turns to complete the fixed extended cross. There are eight correct first moves. The graph chose a clockwise turn of the down face (D), which begins a nine-turn opening. The full-data classical ranker chose a clockwise turn of the right face (R). Exact search found that this move cannot begin a nine-turn opening. This was the first disagreement in dataset order among openings of at least nine turns where the graph was correct and the classical ranker missed.

![Each column tracks five pieces and is labeled by the sixth piece left out. Each row is a possible second move after D (left) or R (right). A green cell means the move reduces that group's exact remaining distance by one. Gray cells preserve it and brown cells increase it. These are the edge types the network observes.](figures/opening_example.png){width=91%}

**Inspecting the message pass in PyTorch Geometric.** For each possible first turn, the graph records how each continuation changes each five-piece distance. The first pass groups continuations by their effect on each piece group. The second sends the updated piece-group information back to those continuations.

```python
mean = TypedMean()
incoming = mean(turn, delta, to_pattern=True)
pattern = pattern + pattern_update(torch.cat([pattern, incoming], dim=-1))
incoming = mean(pattern, delta, to_pattern=False)
turn = turn + turn_update(torch.cat([turn, incoming], dim=-1))
```

The reference layer uses PyTorch Geometric’s mean aggregation once per edge type. Substituting it for the two dense message operations in the trained 24-channel model preserved all 64 first-turn predictions in a check covering 1,152 candidate graphs. The largest absolute score change was 0.00000382. The code and gradient check are in `pattern_witness/pyg_messages.py`.

\newpage

## 1.2 A separate test of legal move sequences

The **Continuation-Tree Graph Neural Network** asks a different question about structure. Suppose every model can see the same 4,050 three-turn continuations. Does it help to know which continuations follow which first turn? The model starts with the fifteen four-piece tables from the earlier system. Its leaf-distance estimator fits 20,000 generated states, and the network trains on a separate 49,999 positions. Messages from later turns flow back only to their legal parent. We change that routing while holding inputs, pool sizes, model width and training budget fixed. In a further control, a perceptron sorts siblings by their best leaf score before processing the whole list.

| Architecture at depth three | Official accuracy, initial run |
|---|---:|
| Classical linear score with three-turn lookahead | 88.65% |
| Standard Flat Multilayer Perceptron | 88.34% |
| Move-Shared Multilayer Perceptron | 88.77% |
| Sorted Move-Shared Multilayer Perceptron | 90.00% |
| Rewired Continuation-Tree Graph Neural Network | 87.89% |
| **Continuation-Tree Graph Neural Network** | **90.37%** |

Across three independent initializations, legal routing beat rewiring by **2.48, 2.40 and 2.28 points**. Averaging the three predictions gave **90.40% versus 87.97%** (paired gain 2.43 points, 95% interval 1.71–3.12). Reordering siblings within a legal branch left all 240 benchmark first choices unchanged. The sorted perceptron ensemble reached **89.96%** (graph gain 0.45 points, interval -0.03 to 0.90). Preserving the grouping of legal futures helps. A perceptron given this grouping recovers much of the benefit.

Search depth mattered more than width in this experiment. With one, two and three turns of evidence, the graph scored 65.77%, 76.19% and 90.37%. At depth three, widening the hidden state from 12 to 20 channels changed validation cross-entropy from 1.129 to 1.127. The selected tree has 2,161 learned parameters. Its standard flat competitor has 477,906. Deeper lookahead requires more distance evaluations per prediction.

**From a ranked move to a solved cube.** The graph prioritizes the branches to explore. An admissible classical bound certifies a shortest opening, and the same stage planner completes the remaining cube for all rankers. On 240 independent official starts, the five-piece graph found **236/240** shortest openings within 16 expanded states, compared with **234/240** for the tuned classical rule and **232/240** for the equal-data linear ranker. All three reached 240/240 within 24 expansions. All full solutions replayed to solved. Mean lengths were **54.99, 55.13 and 54.88 turns**, respectively. The graph averaged 0.15 fewer turns than the tuned rule, with a paired 95% interval spanning 0.73 fewer to 0.44 more. The graph took a median 16.46 milliseconds to generate a complete plan from a scramble with the models and tables already loaded. The tuned rule took 12.28 milliseconds, and the full-data classical ranker took 13.62 milliseconds on the same Apple M1 Pro laptop. Graph plans had five or six named steps. Starting a fresh process with cached tables took a median 1.35 seconds on eight scrambles. The improvement is in identifying the right move when choosing one; the classical search is already fast at recovering from an imperfect first guess.

\newpage

## 1.3 Does the same advantage extend to human choices?

A human need not choose a shortest opening. We therefore measured how often a model recognizes the **actual pair an athlete chose** in a recorded solve. The graph represents 576 possible oriented arrangements of a corner and its partner edge. Edges connect states by moves that a speedcuber can use while preserving a completed cross. A second model learns how a person turns the cube while pursuing a particular pair. At test time we score each possible pair by the likelihood of the two turns just observed. This uses 64,263 training turns with a known target and 3,319 test choices from 59 held-out athletes.

Before an insertion starts, boosted trees with a graph correction picked the actual next pair **71.47%** of the time, compared with 68.94% for the previous graph, 71.17% for feature-matched trees and 57.03% for shortest cross-preserving trigger distance. After two observed turns, the fully neural graph recognized the target **93.37%** of the time, up from **91.65%** for the previous graph (paired athlete interval for the gain 1.05–2.85 points). Its matched flat and candidate-shared inverse-planning perceptrons reached **92.05%** and **92.71%**. Boosted trees with the same inverse-planning formulation reached **93.55%**. On this task, modeling what a cuber would do under each candidate goal mattered more than the choice between strong learners.

With only 6,442 training actions, the physical graph predicted the next human turn given its target with a log loss of **1.228**, versus **1.252** for rewiring and **1.257** for the shared perceptron (lower is better). With the full 64,263 training actions the losses were 0.963, 0.962 and 0.985. This is evidence for a limited-data advantage under the ten-epoch training schedule. The boosted-prior graph generated complete legal plans for all 240 official scrambles and averaged 57.12 turns. Matching a recorded decision and producing a shorter solution are distinct outcomes.


\newpage

## 1.4 Choosing the cross color and the first pair

A second practical decision is which opening to attempt at all. We allowed six possible cross faces and four possible first pairs on each. A method gets a correct answer if it chooses any of the 24 targets with the shortest exact opening on that scramble. Training used 4,000 generated boards with all 24 targets labeled (96,000 board–target examples), plus 640 validation boards. On 1,600 official scrambles, the hand-designed distance bound chose a shortest target 67.31% of the time. Gradient-boosted trees reached 80.56%. Adding predictions from the previously trained four-piece graph raised the tree to 84.63% (gain 4.06 points, paired competition interval 2.56–5.66). Adding the shared perceptron to the same tree gave 84.13%, and a rewired graph gave 84.56%. The direct graph without boosting reached 77.13%, below the direct shared perceptron’s 78.38%.

The exact oracle opening averaged 6.55 turns when all targets were available, compared with 7.97 turns for the fixed target. The graph-augmented tree averaged 6.70 turns. Its complete solutions on the separate 240-start panel averaged 53.64 turns, compared with 53.55 for the feature-matched tree and 55.12 for always choosing the fixed target. The benefit to complete plans came mainly from choosing among goals. The two official panels had no full boards in common after rotation. Removing every board with an individual target input seen in model fitting or validation left 1,511 starts. The graph-augmented tree reached 84.51%, the tree alone 80.61%, the shared-perceptron tree 83.98% and the rewired tree 84.45%.

Increasing the information available changes this comparison. When all six five-piece tables were supplied, a classical two-turn bound with a mean-distance tie breaker already picked **1,598 of 1,600** optimal goals. Giving the frozen graph and classical move ranker identical goal-distance calibration yielded **1,599/1,600** for the graph and **1,600/1,600** for the classical method. Both reached 239/240 on the separate benchmark. Their full plans averaged 52.84 and 53.03 turns, respectively (paired difference -0.19, interval -0.64 to +0.25). The fixed-goal first-turn task leaves more room to test what the graph learns.

**Human move prediction.** We also trained five stage-conditioned networks from scratch on 283,146 human actions, using identical input features and 2,583 updates each. On 108,566 held-out actions, a two-round corner–edge graph achieved 74.90%, compared with 74.28% for one round, 74.58% for the flat perceptron and 72.04% for the previous history-matched boosted trees. The two-round gain over the flat perceptron was 0.32 points (paired athlete interval 0.10–0.49). The earlier graph with retrieval remained stronger at 76.01%.

\newpage

## Supporting studies and full planner details

The preceding sections give the primary comparisons. The following sections document the original practice tool, its real-world data, previously tested models and end-to-end examples.

### From a recommendation to a practice plan

The input is a scramble in face-turn notation, starting white up and green front. The output gives the starting grip, every turn in each numbered step, and the entire solution in the original frame. We require every turn to replay correctly, at most ten instructions, and a response before 15 seconds. The laptop target is two seconds. The time limit refers to generating the plan. Official competition regulation A3a1 sets a strict 15-second inspection limit before starting the solve. This application is for practice. [World Cube Association, regulation A3a1](https://www.worldcubeassociation.org/regulations/#A3a1)

**Research question.** Given the same legal candidate stages, does knowing which stickers touch and which belong to the same piece help a search return a solution that resembles a speedcuber’s? A solver can make a cross on any face. Two different ways of building that cross leave different opportunities for the first corner–edge pair. A stage-aware search can choose between those paths before either one is complete.

![The 54 sticker positions form a typed graph. Gray lines join neighbors on one face. The highlighted triangle connects the front, upper and right stickers of one physical corner. The same construction connects the remaining pieces.](figures/cube_graph.png){width=83%}

\newpage

## 1.5 Which pair is the cuber about to solve?

After making a cross, a speedcuber can insert any of four matching corner–edge pairs. A practice tool must choose one and still provide a legal path to a solved cube. We used the next physically completed pair as a label. A case qualifies if two consecutive stages have direct annotations, at least two choices remain, and replay shows that exactly one new pair was added while the cross and previously inserted pairs were preserved. This produced **9,126 training, 2,818 validation and 3,319 test stages**. Each stage supplies a prediction at its start and a second after observing two face turns. Future turns are used only to label the decision. Held-out data include 1,466 solves by 59 athletes. Each split has distinct athletes and distinct scrambled starting positions, including rotations.

The **Target-Pair Graph Neural Network** tracks the oriented locations of each candidate corner and edge. It computes a message between the two partners, updates their representations and scores the pair relative to the available alternatives. All candidate slots share weights in a common reference frame. Each baseline receives the same pieces, past observations, grip, and exact distance to insert each pair in isolation. The standard perceptron reads all slots at once. A stronger perceptron shares one scoring function across the four candidates. Boosted trees score the same alternatives. The physical graph passes a learned message between each corner and its partner edge. The rewired control sends that message to the next candidate's edge instead.

![Agreement with the actual pair selected by a held-out speedcuber. Points give the percentage of correct choices at each decision time. Lines show 95% intervals from resampling complete athletes. The two panels use the same 3,319 stages.](figures/pair_choice.png){width=100%}

**What accounts for the gain?** At the stage boundary, the graph improved on the exact-distance rule by **25.05 percentage points** (95% paired athlete interval 22.54–29.24) and on the standard perceptron by **4.46 points** (3.26–7.34). The gain over the candidate-shared perceptron was **0.90 points** (0.16–3.15) and over boosted trees **0.51 points** (-0.07 to 1.63). One athlete supplied 1,670 of the stages. Removing that athlete left the graph at 68.83%, the flat perceptron at 62.70% and boosted trees at 67.98%. The two-turn result measures recognition after a person has started a move sequence. Adding a pretrained next-turn model to the trees improved this recognition to 92.59% with graph forecasts and 93.10% with perceptron forecasts.

**Does a chosen pair lead to a full solution?** At 240 distinct recorded cross endpoints the graph chose the human's next pair 164 times, versus 149 for the flat perceptron, 160 for boosted trees and 95 for exact pair distance. All methods finished all 240 solves. A separate standalone test supplied only 240 official scrambles. The planner built a shortest cross, used the graph to select a pair, and generated the remaining stages. Every sequence solved the cube. Graph choices averaged 57.27 turns, compared with 57.00 for the shortest first insertion (paired difference +0.27, interval -0.27 to +0.79).

\newpage

## 1.6 Can the graph find a better opening for a complete solve?

An **extended cross** finishes the four cross edges and one neighboring corner–edge pair simultaneously. We fixed the same six target pieces on every scramble. To train without requiring new human annotations, an exact solver identified **every optimal first move for 69,999 distinct synthetic positions**. One additional generated position was already solved. Another 4,000 positions formed the validation set. An independent breadth-first search checked 2,001 shallow positions. For the main generalization test we used **6,492 distinct official scrambles from 4,757 competitions**, excluding all projected positions in training, validation and the smaller 240-start benchmark. In 5,048 cases a shortest extended cross required at least eight turns.

**Graph construction.** Each of 15 nodes represents one way to choose four of the six target pieces. Its feature is the exact distance to solve those four, before and after a candidate turn. Two nodes exchange a message if they share three pieces. The typed network distinguishes an exchanged edge from an exchanged corner. It scores each of the 18 possible turns with the same weights. Classical iterative-deepening search then considers the high-scoring turns first. Exact pattern distances provide its lower bound and certify optimality of a completed opening.

**Looking two turns ahead.** For each first turn, the ranker examines 15 possible second turns on a different face. The classical score and every network evaluate the same 270 continuations. A small model combines the direct score with scores and pattern distances for the continuations. We fitted its weights on 2,700 validation positions, chose regularization on the other 1,300, then refitted on all 4,000.

| Ranker | Optimal first move, one turn | Optimal first move, two turns | Shortest opening within 32 expansions, two turns |
|---|---:|---:|---:|
| Tuned classical pattern distances | 64.97% | 71.72% | 176/240 |
| Standard Multilayer Perceptron | 65.57% | 76.49% | 182/240 |
| Move-Shared Multilayer Perceptron | 67.41% | 79.14% | 184/240 |
| Typed Pattern-Overlap Graph Neural Network | 68.39% | **79.17%** | **186/240** |
| Same graph after rewiring | 68.18% | 79.34% | 185/240 |

With two-turn lookahead, the graph gained **7.46 percentage points** over tuned classical scoring (95% paired competition interval 6.40–8.48) and **2.68 points** over the standard perceptron (1.76–3.56). Its 0.03-point lead over the move-shared perceptron had an interval of -0.57 to +0.66. Rewiring also preserved performance. Lookahead itself added 10.78 points to the graph. On the 5,048 harder starts the graph reached 75.46%, ahead of the classical ranker by 8.20 points (6.94–9.44) and the flat perceptron by 3.33 points (2.26–4.46). Giving every competition equal weight preserved the overall classical gap (7.40 points). On 240 starts it found ten additional shortest openings within 32 expansions compared with the classical ranker (gain 4.17 points, interval 1.25–7.08). Both found all 240 at 256 expansions. The two-turn graph’s complete solutions averaged 55.10 turns. Classical scoring was faster in this CPU run, taking 0.75 seconds across the panel versus 16.85 seconds for graph scoring and search.

**Downstream effect.** On 240 official starts with identical later-stage code, planning an ordinary shortest cross first averaged **60.85 turns per full solve**. Planning the cross and pair together averaged **54.98** with the basic pattern-overlap graph, **55.03** with the typed graph and **55.12** with the tuned classical score. All four methods solved 240/240. The first graph saved **5.87 turns** against an ordinary cross (paired 95% interval 4.95–6.80). The improvement mainly comes from planning both subgoals together. Only the six-piece opening has an optimality guarantee.

\newpage

## 1.7 What does the graph add to ordinary human move prediction?

We trained a **Flat Piece Multilayer Perceptron** with 350,320 parameters against the 350,347-parameter **Corner–Edge Pair Graph Neural Network**. Both received identical oriented piece features, all 96 geometric match indicators, two preceding moves, the same prior, examples in the same order and 4,320 optimizer updates for each of two seeds. Each model also had an identical opportunity to retrieve similar training moves using its own representation.

| Matched predictor | All 108,566 test actions | 66,671 direct turns on unfamiliar boards |
|---|---:|---:|
| Flat Piece Multilayer Perceptron | 74.56% | 73.84% |
| Corner–Edge Pair Graph Neural Network | 75.14% | 74.49% |
| Flat Piece Multilayer Perceptron with retrieval | 75.60% | 74.72% |
| Corner–Edge Pair Graph Neural Network with retrieval | 75.96% | 75.15% |

With retrieval, the graph gained **0.43 points** on unfamiliar direct turns (paired 95% athlete interval 0.29–0.67). On the earlier 240 complete-plan opening benchmark, the graph covered the observed cross color and first turn in three suggestions on 129 scrambles (53.75%), compared with 126 (52.50%) for the perceptron. The paired interval for this difference was -1.84 to +4.41 points. The matched comparison uses two preceding moves. The longer-history mixture in the next section is a separate system.

**An executable graph check.** The typed overlap model uses four directed relations according to whether the incoming and outgoing piece of a pattern is a corner or an edge. The PyTorch Geometric implementation uses a source-to-target edge list and a normalized weight for each edge. Its update has the following form, where each entry in `relations` is a graph on the same 15 nodes.

```python
messages = [layer(node, g.edge_index, g.edge_weight) for g in relations]
node = node + model.message(torch.cat([node, *messages], dim=-1))
```

Using the trained weights, this implementation reproduced all 4,320 move scores on the 240 official scrambles within 0.000002 of the dense training implementation. This checks the edge direction, relation ordering, and normalization independently.

\newpage

## 1.8 Which past moves help on an unfamiliar board?

A speedcuber can recognize part of a familiar algorithm on a cube they have never seen. We tested this idea with a memory of **283,146 human training decisions**. The Corner–Edge Pair Graph Neural Network represents each position as 160 numbers summarizing the observed pieces, their possible pairings, and recent moves. Given the current board, we retrieve the 64 most similar training positions by cosine similarity among positions with the same immediately preceding action. Nearby examples vote for their recorded next action. Validation assigned those votes 26% of the final prediction and the existing graph policy 74%.

The matched retrieval control sees identical training rows and searches the same candidates using 160 principal components of board and history features. Its validation-selected vote weight was 4%. A second classical control fits boosted trees on five board positions reconstructed from the observed four preceding moves, with ten prior moves and a frequency model. All thresholds and mixture weights were chosen on validation. The 108,566 test actions come from 65 people whose solves were absent from training. The stricter set excludes notation expansions and boards seen in training under any cube rotation.

| Next-action predictor | All test actions | Direct turns on unfamiliar boards |
|---|---:|---:|
| Five-board boosted trees and move counts | 71.99% | 70.29% |
| Nearest neighbors using raw piece features alone | 64.66% | 61.13% |
| Nearest neighbors using graph representations alone | 72.69% | 71.02% |
| Earlier graph with simulated candidate moves | 75.32% | 74.50% |
| Existing graph plus raw-feature retrieval | 75.35% | 74.51% |
| **Existing graph plus graph-based retrieval** | **76.01%** | **75.07%** |

On unfamiliar direct turns, graph-based retrieval gained **4.79 percentage points** over the five-board trees (paired 95% athlete-bootstrap interval 4.26–5.35), and **0.57 points** over the previous best graph (0.45–0.88). Even when all ten preceding actions were also directly observed, the new model reached 80.48% versus 79.78% on 41,298 turns. The largest stage gain over the earlier graph was in the last layer, from 83.48% to 84.79%, where repeated algorithms offer reusable move sequences.

**What did the graph contribute?** With neighbor votes alone, correct corner–edge connections beat degree-matched rewiring by 0.49 points overall (0.35–0.74). In the final mixture, both variants use the same strong physical graph for their base predictions and their accuracies differ by less than 0.01 points. This isolates learned similarity as a useful source of additional information while limiting the claim about the exact connections.

![Left, accuracy on directly recorded turns from unseen board configurations. Right, agreement with a cuber’s cross color and first turn. An open point is the first-ranked complete plan. A filled point counts a match in any of three complete plans.](figures/retrieval_joint.png){width=96%}

\newpage

## 1.9 Does the graph improve a decision that changes a complete solve?

**Opening choice.** Choosing white for the cross can make one first turn attractive. Choosing red can make another turn better. We fit one joint distribution over six colors and 18 face turns. Its inputs include exact distances to each cross after a proposed move and a graph estimate of the turn in possible grips. One or zero initial grip changes are considered. Directly identifiable cross colors supervise 4,325 of 4,479 training solves. The remaining solves supervise the first turn alone. Ranking complete plans uses the resulting joint probabilities, with identical legal candidates for all models. Subsequent stages use the same classical continuation.

On 1,764 held-out human openings, summing over possible cross colors predicted the first physical turn correctly **31.58%** of the time, versus **28.85%** for our earlier graph model trained on the first turn alone (gain 2.72 points, interval 0.90–3.93). From a fresh process, three complete opening suggestions took a median 2.35 seconds on 12 official scrambles (maximum 2.45). All 36 paths passed replay. Both choices were directly identifiable on 1,676 starts. The unconstrained graph’s top three covered 48.09% of these joint choices. The following test additionally requires every predicted choice to start a complete executable solution.

| Complete-plan opening model | Matching first-ranked plan | Match among three plans |
|---|---:|---:|
| Exact cross distances | 58/240 (24.17%) | 108/240 (45.00%) |
| Distances and boosted trees | 60/240 (25.00%) | 117/240 (48.75%) |
| Distances and rewired graph | 65/240 (27.08%) | 127/240 (52.92%) |
| **Distances and physical graph** | **68/240 (28.33%)** | **129/240 (53.75%)** |

This additional panel contains 240 distinct held-out human starts outside the earlier multi-person panel. A deterministic hash chose the starts. All methods ranked the same **7,616 replay-verified plans**. The recorded joint opening appeared somewhere in the available plans on 77.92% of starts. With three suggestions the physical graph gained **8.75 points** over exact distances (95% athlete interval 3.08–12.78) and **5.00 points** over boosted trees (1.14–8.53). The sample includes 34 people, with 129 starts from one athlete. Removing that athlete left 111 starts on which coverage was 58.56% for the graph and 50.45% for exact distances. Giving each athlete equal weight produced wider intervals that included zero. On the smaller panel with several people per scramble, top-three coverage was 45.90% for the graph and 39.40% for distances across 39 eligible starts. These results describe a practice choice offered to a recorded cohort. Later turns need only solve legally.

**Complete trajectories.** In a separate test on 240 official scrambles, the retrieval-guided beam solved all 240 within eight instructions. Its plans averaged 63.43 face turns and scored -1.520 on the independent human-style evaluator. The previous graph averaged 63.39 and scored -1.510. The improvement in next-turn prediction did not produce a reliable improvement in full-plan style. A fresh process rebuilt the retrieval index for every timing trial. The median was 6.36 seconds over 12 runs and the maximum was 11.57 seconds. All met the 15-second limit, and none met the two-second target.

\newpage

## 1.10 Does the pair-choice result reproduce on Google Cloud?

A Google Vertex AI custom training job fit the physical graph, the rewired graph, the flat perceptron and the candidate-shared perceptron on one NVIDIA Tesla T4. Each architecture ran twice with the same two seeds as the local reference, 24 epochs and 1,728 optimizer updates per fit. The worker produced all eight checkpoints and test prediction arrays. Its logs record CUDA gradients and optimizer states for **13,824 updates**. The job succeeded after 3 minutes 1 second of provider-reported runtime. GPU time and initial provisioning time are recorded separately.

| Pair-choice model on the NVIDIA Tesla T4 | At the stage boundary | After two observed turns |
|---|---:|---:|
| Flat Multilayer Perceptron | 64.39% | 78.55% |
| Candidate-Shared Multilayer Perceptron | 68.36% | 91.32% |
| Rewired Target-Pair Graph Neural Network | 66.89% | 90.63% |
| Target-Pair Graph Neural Network | 68.79% | 90.75% |

The cloud-trained graph gained **4.40 points** over the flat perceptron before the first turn (paired athlete interval 3.23–6.48), and **12.20 points** after two turns (10.36–12.92). At the boundary its gain over rewiring was 1.90 points (0.91–3.12), while its 0.42-point gain over the candidate-shared network had an interval of -0.30 to +1.63. After two turns the candidate-shared network led by 0.57 points. Applying the cloud checkpoints to the standalone solver produced **240/240 complete solves**, averaging **57.03 turns** against 57.00 for the shortest first insertion. At the 240 recorded human cross endpoints, the cloud graph matched the human's chosen next pair 161 times, the flat network 155 times, and the trees 160 times. All selected paths reached the solved cube.

\newpage

## 1.11 Earlier local GPU experiments

The Apple M1 Pro GPU ran forward passes, backpropagation and optimizer updates through PyTorch’s Metal backend. We used it to test two different explanations for the gap between human-move imitation and full planning.

**Following pieces over time.** We reconstructed the previous four boards by undoing the last four observed actions. Messages along the same physical piece across five boards were compared with messages along permuted pieces of the same type. Each arm took 3,324 optimizer updates and saw 3,397,752 labeled actions including repeats. The stand-alone physical model reached 59.42% versus 58.87% for the permuted model (paired gain 0.54 points, interval 0.15–0.70). Validation assigned this new model a 2% weight when combined with the existing graph, and zero weight to the permuted version. Combined accuracy remained 75.29%. The history-matched trees listed in Section 1.1 reconstruct the same boards and use the current orientation and location of each piece.

**Scoring in the scramble’s frame.** The original graph scores each proposed turn as the cuber sees it after a change of grip. The evaluator scores turns as seen from the scramble’s original grip. We trained a graph for this second frame on **238,771 canonical physical turns**. Both physical and rewired arms trained for nine epochs, with 2,799 GPU updates each. We merged or canceled adjacent turns of the same physical face before training and independently replayed each complete demonstration. The 18-action vocabulary here differs from the 27 observed actions used in Section 1.1.

| Reranker for the same 12 candidates per scramble | Mean face turns | Mean independent style score |
|---|---:|---:|
| Previous held-grip graph and frequency model | 65.60 | -1.482 |
| Fixed-frame graph | 60.83 | -1.384 |
| Fixed-frame boosted trees | 61.78 | -1.369 |
| Fixed-frame four-turn frequency model | 67.25 | -1.334 |

All four rerankers returned a replay-verified complete solution on all 240 starts. Relative to the previous reranker, the revised graph selected plans with **4.78 fewer turns** (3.38–6.20 fewer) and **0.099 higher style** (0.072–0.123). This system comparison also changes the training targets and the ranking score. The fixed-frame trees reached 62.20% next-turn accuracy on 92,366 canonical test turns versus 61.52% for the physical graph and 60.23% for its rewired control. On whole plans the graph saved 0.95 turns over the fixed-frame trees, while the trees scored 0.015 higher on style. Six of the twelve candidates per scramble were generated with the frequency model, which also achieved the best style score in this pool.

The accompanying repository includes the fitted models, full move sequences, per-scramble comparisons and commands to reproduce the experiments. All intervals in Sections 1.1–1.3 quantify sampling variation conditional on the fitted weights. Repeated use of the existing benchmark makes model comparisons exploratory.

\newpage

## 2. Where the supervision comes from

The World Cube Association publishes scrambles, competition results and times. The moves actually executed come from community reconstructions of videos or recorded solves. We obtained a pinned public archive combining **reco.nz** and **CubeRoot**, retained the original solve URL and reconstructor credit, and replayed every retained trajectory. We used the two-handed competition distribution for the end-to-end benchmark. The broader human training archive includes unofficial solves. [Cubalyze snapshot](https://github.com/Doritozz05/Cubalyze/tree/2c6fa215eec8eb13459e922d27029d3b05e55a5b/apps/web/public/recon-data) · [reco.nz](https://reco.nz/about) · [World Cube Association export](https://www.worldcubeassociation.org/export/results)

| Human split | People | Full solves | Recorded or normalized actions |
|---|---:|---:|---:|
| Planning-policy training | 273 | 4,505 | 283,146 |
| Validation and search tuning | 32 | 1,453 | 94,296 |
| Held-out policy test | 65 | 1,764 | 108,566 |
| Separate style evaluator | 48 | 2,367 | 146,612 |
| **Total** | **418** | **10,089** | **632,620** |

We identified 12,076 potential human trajectories using the **Cross, First Two Layers, Orientation of the Last Layer, Permutation of the Last Layer** method (CFOP). Parsing, missing moves or failed replay eliminated 823. We removed 254 duplicate person/start pairs and 910 shared starts from lower-priority splits. The remaining solves span 9,848 distinct starts up to 24 proper cube rotations. Several people can solve the same scramble within one split. Athlete identities and rotation-equivalent starts stay in one split. The archive favors recorded, often very fast performances.

**Labels.** Each action has a next-turn label, a seven-way stage label and the number of recorded actions remaining. Direct annotations supply 589,257 stage labels. Ordering annotated pairs supplies 13,605, and physical checkpoints supply 29,758. On held-out directly annotated cross endpoints, 96.3% show a completed cross under a retrospectively fitted base color. The analogous fourth-pair rate is 97.8%. We retain 18 face turns and nine viewing rotations. Of the emitted actions, 39,950 are observed viewing rotations, and 24,837 are rotations introduced when expressing wide or slice moves. Distances learned here describe a human path’s remaining work. They are upper bounds on shortest solution length.

**Synthetic pretraining.** A classical staged solver completed 6,500 separate World Cube Association scrambles, producing 435,001 labeled actions. The total dataset has **1,067,621 state–action examples**. The 240 benchmark starts come from 240 competitions, separate from the 4,760 competitions supplying synthetic training scrambles. Every benchmark start was screened against the human and synthetic archives under all proper rotations.

**Relation to previous work.** Kociemba developed a two-phase search, while DeepCubeA learned a distance heuristic to search for short paths. Kybos learned to imitate a particular speedcuber within the stages of CFOP. We test imitation across hundreds of people, compare the physical graph to a rewired counterpart, and evaluate decisions against multiple people solving identical scrambles. Other neural search work has used diffusion distance to find short paths across cube sizes. The specific question here is which graph structure helps predict human choices and select full teaching plans. [Kociemba](https://kociemba.org/cube.htm) · [DeepCubeA](https://www.nature.com/articles/s42256-019-0070-z) · [Kybos](https://arxiv.org/abs/2612.06477) · [Diffusion-based cube search](https://proceedings.neurips.cc/paper_files/paper/2025/hash/fb82011040977c7712409fbdb5456647-Abstract-Conference.html)

\newpage

## 3. How the graph changes a solution

Each sticker has a six-way color and a 54-way position. Its two edge types give 144 directed within-face edges and 72 directed same-piece edges. At each layer, the **Relational Graph Convolutional Network** learns separate weights for a sticker itself, neighboring stickers on the same face, and other stickers on its piece. For each relation $r$ it averages incoming messages and applies a learned transform $W_r$. This makes a neighboring green sticker on the same face a different observation from a green sticker attached to the same corner. [Relational graph convolution](https://arxiv.org/abs/1703.06103)

The state-only model pools the node representations and predicts the next move, the stage and the remaining length. The history-aware version also pools over each face and moving layer, adds the previous two actions, and uses a smoothed human three-move frequency model as a starting score. The graph model and its parameter-matched control receive the same state, history, prior, outputs, and training budget. In the control, a sticker’s own features replace its neighbors’ messages. This isolates the value of sending information between physical positions.

**Corner–edge representation.** A person completing the first two layers inserts a corner and its matching edge together. The new network has 20 position-specific piece nodes (8 corners and 12 edges) and 24 possible pair relationships. It first reads each piece’s ordered sticker colors relative to the current centers. It then computes a shared learned message from the two pieces and indicators of color agreement on their contacting sides. Each piece averages its incident messages. The readout retains the identities of all pieces and possible pairs in the current grip, alongside the two preceding moves. It has the same three tasks as the original model. A matched control permutes the 12 edge endpoints so that none of the 24 links is physically correct. It retains every node degree, parameter count, and training example. The ablation changes both the messages and the pair features computed on each link.

**Search and compilation.** Starting from all six possible cross colors, the planner proposes legal stage segments. It branches over ways to build the cross, which pair to insert next and last-layer setups. A width-three beam retains promising partial plans. After every candidate segment, an independent physical check confirms the cross and previously completed slots remain solved at the boundary. The model scores every action inside the segment, including its stage. Lower scores survive:

$$C(p)=|p|+0.2\,\widehat d(s)+\beta\bigg[-\sum_{t\in p}\log\pi(a_t\mid s_t,h_t)-\gamma\sum_{t\in p}\log P(k_t\mid s_t,h_t)\bigg].$$

Here $h_t$ contains earlier actions and $k_t$ is the proposed CFOP stage. Twenty-four validation scrambles from different athletes selected $\beta=8$ and $\gamma=2$. At the endpoint, all stickers must have their solved colors. The compiler prints the grip and moves in the chosen grip, labels the orientation case by its standard number, and names the permutation. Both the displayed instructions and the original-frame turns are replayed independently.

**How human style is measured.** A second next-turn network is trained using only the reserved 48-person evaluator fold. Of these people, 41 supply 125,119 normalized training face turns and seven supply 1,954 validation turns. The revised style score is mean log probability under this frozen evaluator, in natural-log units per face turn. It uses moves in the starting frame, merging adjacent turns on the same face exactly as in judge training. Higher is better. The earlier report scored emitted turns before this final merge. Archived outputs include both values. Move counts here describe the printed solution before any merge. This evaluator never supplies search gradients or ranks candidates at test. Its scores on the separate development scrambles did select search weights. We also report literal move count, printed steps, latency, progress through physical milestones, and grip proxies. The physical measurements provide checks independent of learned style.

\newpage

## 4. Improving human move prediction on the same data

Every neural and tree result below uses the same held-out 108,566 actions from 65 people. All revised policies learn from the same 283,146 actions of 273 training athletes. The seven human stages supervise the stage head; remaining-work error is measured in recorded actions. Each split is disjoint by person and scrambled starting state.

| Human next-action predictor | Top 1 (%) | Top 3 (%) | Stage (%) | Error (actions) |
| --- | ---: | ---: | ---: | ---: |
| Sticker network, longer training | 56.45 | 83.25 | 85.30 | 6.71 |
| Boosted trees, original features | 62.06 | 85.23 | 85.70 | 6.41 |
| Boosted trees, piece features | 71.79 | 89.02 | 89.71 | 6.01 |
| Rewired pieces, single | 73.79 | 89.35 | 90.75 | 6.43 |
| Physical pieces, single | 74.21 | 89.57 | 91.68 | 6.13 |
| Rewired pieces, two seeds | 74.78 | 89.87 | 91.30 | 6.27 |
| Physical pieces, two seeds | 75.14 | 90.09 | 92.09 | 6.00 |

**What changed.** At 1,658,880 presentations, the change from sticker to piece representations raised next-move accuracy from 56.45% to 74.21%. The piece network has more parameters (350,347 versus 51,515) and reads oriented piece features as well as pair messages. Rewiring only the 24 pair connections reduced next-move accuracy from 74.21% to 73.79% and stage recognition from 91.68% to 90.75%. The paired 95% interval for the single network’s next-move gain was 0.14–0.57 percentage points, resampling athletes.

**What another pass bought.** We ran 25 additional training blocks on each first-seed piece network, for 4,423,680 cumulative presentations. The first physical model’s validation log loss was 0.8002, versus 0.8066 for the best continuation. Validation retained the original checkpoint. Training a second independent initialization and averaging the two distributions worked better. At 3,317,760 presentations across the two members, the selected ensemble reached **75.14%** top-one accuracy, **90.09%** top-three accuracy and **92.09%** stage recognition. The rewired ensemble reached **74.78%**, **89.87%**, and **91.30%**. The physical ensemble beat piece-feature trees by **3.35 percentage points** in next-move accuracy (athlete bootstrap 95% interval **2.82–3.57**).

**Could the network be recognizing familiar positions?** On the 78,776 test decisions whose center-normalized board never appeared in training under any of 24 proper rotations, the single piece graph still predicted **69.52%** of moves. The rewired network scored **69.27%**, the longer-trained sticker graph **51.53%**, and the original boosted trees **55.97%**. On the same subset, the two-seed graph reached 70.67% and the piece-feature trees 66.57%, a gain of 4.10 percentage points (3.36–4.44). The ensemble’s physical-versus-rewired difference was only 0.17 points (-0.08 to +0.42). Restricting to new boards changes the mix of stages and difficulty.



\newpage

## 5. Does a better predictor return a better full solve?

All methods start from the same 240 official scrambles. Each staged plan is independently replayed from the scramble using the displayed hold and the complete fixed-frame turns. The number of printed steps never exceeded eight for the revised piece planner. Values are means except for warm latency, which is the median in seconds.

| Planner | Solved | Turns | Style | Median s |
| --- | ---: | ---: | ---: | ---: |
| Rule-based CFOP | 240/240 | 65.8 | -1.823 | 0.021 |
| Original move-frequency model | 240/240 | 60.0 | -1.662 | 0.072 |
| Original sticker network | 240/240 | 60.3 | -1.636 | 0.091 |
| Rewired pieces | 240/240 | 61.1 | -1.670 | 0.099 |
| Piece-feature trees, same beam | 240/240 | 60.9 | -1.665 | 0.151 |
| Physical pieces | 240/240 | 61.5 | -1.642 | 0.096 |
| Physical pieces + short crosses | 240/240 | 59.2 | -1.588 | 0.117 |
| Physical pieces + short crosses + prior | 240/240 | 62.8 | -1.508 | 0.119 |
| Short crosses + prior only | 240/240 | 66.9 | -1.493 | 0.131 |
| Original trees + short crosses + prior | 240/240 | 64.5 | -1.440 | 0.188 |
| Piece-feature trees + short crosses + prior | 240/240 | 64.2 | -1.515 | 0.165 |

On the ordinary beam, physical edges improved style over rewired edges by 0.028 (paired 95% interval 0.007–0.050). Against piece-feature trees in the identical beam the graph gained 0.023 (0.002–0.045) in canonical style. On emitted turns the difference was 0.022 (-0.002 to +0.045). With short crosses and the four-move prior, the physical graph’s difference from the rewired graph was 0.002 (-0.018 to +0.022). The combined single graph used 4.16 fewer turns than the same prior alone (3.02–5.28 fewer), with an inconclusive style difference. The combined graph’s cold response, including interpreter startup and cross-table construction, had median 1.62 s and maximum 1.71 s across 12 starts; 12/12 were below two seconds. All 240 warm runs were below two seconds.

**Reading the search result.** Adding short cross candidates to the single piece model, with no change to its weights, saved 2.32 turns and increased the score by 0.054 (95% paired interval 0.022–0.087). Averaging turn costs reduces the bias toward short prefixes. Combining the graph with a frequency model of the last four turns expressed in the starting frame further increased its score but added turns. With the combined search, graph minus piece-feature trees was +0.007 in style (-0.017 to +0.031). Trees using the original features scored highest at -1.440 while averaging 64.45 turns, versus 62.79 for the graph. The architecture with highest next-move accuracy need not win this search problem.

**Short alternatives.** Kociemba’s two-phase solver solved all 240 in 20.8 turns on average. Under a 1.8-second per-start CPU search budget, DeepCubeA solved 124/240, with 34.6 turns among successes. On the first 60 starts the original network also reranked short paths drawn from both solvers. Its selected paths averaged 25.3 turns. These methods optimize a different objective from stage-by-stage practice.

**What can be inferred.** We repeatedly compared architectures and search rules on the original cases, as an exploration. The intervals resample the same 240 scrambles. They quantify paired variation within this set and do not correct for model or search selection. A frozen evaluator trained on different athletes measures resemblance under its own predictions. The following comparison uses recorded human choices directly.

\newpage

## 6. Would a cuber choose the same opening?

We identified every exact official starting position in the human test fold with at least two different recorded solvers. This yielded 103 recordings, 42 starts and 12 athletes. Six starts also appeared in the earlier 40-scramble matched evaluation. For each start, we measured the share of people whose decision matched the planner and averaged these shares across starts. The human comparison draws one of the recorded solvers and compares their choice with the other people on that start. The cross-color comparison requires at least two unambiguous annotated cross completions, leaving 36 starts.

| Who made the choice? | First turn (42 starts) | Cross color (36 starts) |
| --- | ---: | ---: |
| Another cuber on that scramble | 40.4% | 63.2% |
| Most frequent training choice | 8.3% | 52.3% |
| Original boosted trees | 13.9% | 34.4% |
| Physical pieces | 13.1% | 29.7% |
| Physical pieces + short crosses | 15.1% | 30.8% |
| Physical pieces + short crosses + prior | 11.5% | 32.3% |

**A bottleneck before the network runs.** The original generator offered a mean 8.83 different first turns out of 18. At least one cross candidate began with the person’s recorded turn in 54.0% of cases averaged by start. Only 15.8% offered both their first turn and their cross color. To test this constraint, we built a lookup table for the four cross edges. It gives the exact remaining cross distance for each of 190,080 legal four-edge positions per color. We added up to four short cross completions per color with different first turns. Every added path completes the cross within one face turn of the shortest cross.

![What the search offered and what it actually selected are different measurements. Coverage counts a match anywhere among legal cross proposals. Agreement counts a match in the returned plan. All bars use the same repeated human starts within their panel.](figures/opening_choices.png){width=91%}

The expanded generator offered 15.50 different opening turns on average. Coverage rose to 94.8% for the human opening turn and 72.7% for the turn together with the correct cross color. The single piece planner selected the recorded turn on 15.1% of these starts averaged across people, compared with 13.1% originally. Two people agreed on 40.4%. The gap locates a ranking problem even when the desired action exists. A training-fold constant cross-color preference also outperforms several planners on this small, concentrated cohort. These data do not measure the ease of physically executing or memorizing a plan.

\newpage

## 6.1 Where graph structure helps human imitation

The graph sees the 12 edges, eight corners and 24 possible corner–edge pair slots. A turn such as `R` can serve different purposes depending on which corner and edge it moves. To represent longer move patterns, we trained a network on ten previous actions to predict what comes next at each solve stage. The graph estimates the current stage from the board. The final prediction combines this estimate, the graph’s next-turn probabilities and a frequency model that backs off to shorter histories. Training used 283,146 actions from 4,505 human solves. We selected the temporal checkpoint, smoothing and combination weights on 16,384 validation actions. Every test input stops immediately before the action being predicted.

| Predictor on the same 108,566 human actions | Correct next action |
|---|---:|
| Ten-action frequency model | 51.11% |
| Piece-feature boosted trees with ten-action frequency counts | 71.90% |
| Piece-feature boosted trees with the same temporal network | 72.02% |
| Two-seed piece graph with two previous actions | 75.14% |
| Ten-action model with degree-matched rewired pieces | 74.91% |
| Ten-action model with physical piece connections | 75.29% |

The temporal graph led trees with the same temporal network by **3.27 percentage points** (95% athlete-bootstrap interval 2.71–3.51). Replacing its physical connections with a degree-matched rewiring cost **0.38 points** (0.18–0.55). The biggest advantage over trees appeared during the first two layers, where pairing is the actual subtask. Longer history added only **0.15 points** (0.09–0.35) to the prior graph.

**Directly observed turns.** Wide and slice moves in source notation can expand into several labeled actions. We repeated the comparison on 66,671 direct face turns whose board never appeared in training, including under any of the 24 cube rotations. The graph reached 74.47%, against 70.17% for the same-history tree model. The paired difference was **4.30 points** (3.58–4.70). The original graph reached 74.49%. On the stricter 41,298 actions preceded by ten unexpanded actions, the temporal graph reached 79.76% and the comparable tree 75.09%. Graph structure helps recognize real face turns even where longer history adds little.

**Simulating candidate moves.** A small shared network scored the changes in piece and cross features that would result from each of the 27 legal next actions. Adding this score took graph accuracy from 75.29% to 75.32%, a gain of 0.04 percentage points (-0.003 to +0.116). A tree-based model given this same learned correction and move counts reached 72.26%. The interval includes zero. On the 66,671 direct face turns from unfamiliar boards, the physical graph with candidate simulation reached 74.50%, versus 70.29% for the tree model with identical neural corrections (difference 4.21 points, interval 3.44–4.63).

![Left, next-action prediction with the same ten-action history. Right, first physical turn of a complete returned plan on 42 multi-person starts. Intervals on the right resample scrambles. The paired differences use identical starts for each method.](figures/temporal_openings.png){width=95%}

\newpage

## 6.2 What changes when the model must return a full plan?

**A targeted opening decision.** For each possible first face turn, we counted exactly how many moves remain to build each of the six crosses. A conditional logistic model learns how humans trade off these distances against preferences for particular turns. The graph hybrid adds the probability of taking the turn directly or after an initial change of grip. It fits on 4,479 eligible training solves. Both models choose from identical verified complete plans, one for each offered opening turn and cross color. Their later stages use the same rule-based continuation. The generator supplied **1,303 complete candidates** across 42 starts with 103 recorded human solutions.

| First turn of returned full plan | Agreement averaged over 42 starts |
|---|---:|
| Previous short-cross graph planner | 15.08% |
| Classical exact-cross-distance ranker | 25.24% |
| Ranker plus rewired graph | 29.29% |
| Ranker plus physical graph | 31.67% |
| Agreement between two recorded people | 40.40% |

The opening-focused system gained **16.59 points** over the previous planner (paired 95% interval 6.11–27.62). That comparison changes the objective and search. Adding the physical graph to the matched classical ranker gained **6.43 points** (-1.51 to +15.24). On all 1,764 held-out solve openings, independent of the complete-plan candidate restriction, the hybrid reduced log loss from 2.298 to 2.269 (paired change -0.029, interval -0.066 to -0.010). Top-choice agreement there was 28.85% versus 28.23%. The opening measure concerns only the first physical turn of a verified full solution. The subsequent stages use a shared classical continuation.

**Two ways to use the same temporal policy.** On the 240 competition starts, inserting it into the stage beam returned **240 verified complete solves**, averaging **63.39 face turns** in at most eight instructions. The analogous beam guided by ten-action frequencies averaged 65.07 turns. The graph used **1.68 fewer turns** (0.89–2.45 fewer) and improved the independent human-style score by **0.029** log-probability units per turn (0.003–0.055). Against piece-feature trees with the same temporal network, the graph used 63.39 versus 64.00 turns, with mean style scores -1.510 and -1.508. Both paired intervals included zero. The rule-based human-method solver averaged 65.78 turns and scored -1.823.

In a second experiment every ranker received the same 12 complete candidates per start, generated by shortest-path and move-frequency objectives across six cross colors. All **2,880 candidates** passed independent replay. The graph chose 65.60-turn plans and scored -1.482. The initial-frame four-turn frequency model scored higher at -1.335 with 67.38 turns. The generators used that model’s objective to construct half the pool. The difference illustrates how candidate generation and the evaluator’s frame affect which model wins.

When each branch also used the simulated action effects, the graph averaged 63.33 turns versus 64.32 for the equally augmented trees. The graph used 0.99 fewer turns (0.23–1.75 fewer). Its style difference was -0.009 (-0.030 to +0.011).

The temporal beam took a median of 0.12 seconds per scramble once loaded. Starting a new process on 12 evenly spaced scrambles raised the median to 1.74 seconds, with all 12 under two seconds. Full-pool reranking took 2.58 seconds at the cold median. The opening-focused planner took a cold median of 2.31 seconds across 12 starts and a maximum of 2.45 seconds. All 36 cold runs met the 15-second proposal target on the local Apple M1 Pro. The published openings, per-solve scores, relative frequencies and complete moves allow these measurements to be checked separately.

\newpage

## 6.3 Can the graph find a partner across the cube?

The piece graph connects pieces at adjacent locations. A cuber can also recognize that a green–red edge belongs with a green–red–white corner while those pieces are still far apart. We added a second set of graph connections based on the pieces’ two shared colors. As pieces move, these connections follow them. Each message carries the pieces’ oriented colors, their current and home locations, and their relative position. In an independent geometry check over 1,075 test boards, all 25,800 proposed pairs shared the correct colors. The pieces were physically separated in 53.3% of the pairs.

We trained this extra message function on top of the same frozen single graph in two arms. The control permuted the twelve edge identities, preserving node degrees and removing all correct color partnerships. Both arms had the same parameter count and saw seven passes through the same 283,146 training actions, in the same order. Validation could keep the original model. This compares the value of the new relationship under a matched training budget.

| Single-network predictor | All 108,566 actions | 66,671 direct turns on unfamiliar boards |
|---|---:|---:|
| Original piece graph | 74.21% | 73.34% |
| Extra messages between false partners | 74.27% | 73.49% |
| Extra messages between true color partners | 74.28% | 73.55% |

True-partner messages improved the single graph’s accuracy by **0.20 points** on the direct-turn subset (95% interval 0.11–0.39). Replacing false partners with true partners improved accuracy by only **0.06 points** (-0.02 to +0.20). The true-partner model also gave the recorded move slightly higher probability on this subset, improving log loss over the false-partner control by 0.00064 (0.00014–0.00161). Overall accuracy provides little evidence that long-range color pairing is responsible for the gain. The stronger result is that a graph using nearby pieces already predicts human pair-insertion moves well.

Each of the three graph arms also returned full solutions for all 240 scrambles. The true-partner model averaged 62.85 turns, the false-partner model 62.99, and the original single graph 62.87. In the paired true-versus-false comparison, the interval for the change in turns was -0.55 to +0.26. The same comparison in the independent style score was -0.010 (-0.024 to +0.003). Changing these long-range links had no clear effect on the completed plans.

\newpage

## 7. What the original sticker models learned

All primary entries use the same **108,566 test decisions** from 65 unseen speedcubers. Top-three counts a prediction as correct if the recorded human action is among the three highest-scoring moves. Remaining-work error is mean absolute error in actions.

| Predictor | Top 1 (%) | Top 3 (%) | Stage (%) | Error (actions) |
| --- | ---: | ---: | ---: | ---: |
| Relational graph convolution | 12.0 | 35.3 | 63.9 | 7.68 |
| Edge-feature graph isomorphism | 13.4 | 37.7 | 64.1 | 7.61 |
| Graph attention v2 | 7.7 | 25.0 | 60.1 | 8.03 |
| Flat multilayer perceptron | 16.8 | 45.3 | 52.5 | 9.03 |
| Sticker Transformer | 16.2 | 42.2 | 43.3 | 10.13 |
| Move history, self-messages | 49.9 | 79.9 | 74.8 | 7.82 |
| Move history, physical graph | 49.1 | 79.0 | 79.0 | 6.98 |

The state-only architectures in the first five rows share the same training budget, 48-way training augmentation and three prediction tasks. A classical three-move history model reaches 42.86% next-turn accuracy. Gradient-boosted trees using the same history plus engineered cube features reach 55.24%, above the primary graph model on this single task. A flat model is competitive on individual turns. The graph models are stronger at recognizing stages. For the history-aware model, replacing physical messages with self-messages **raises** move accuracy by 0.79 percentage points and **reduces** stage accuracy by 4.12 points. With the physical edges, remaining-work error falls by 0.85 actions. Athlete-clustered 95% bootstrap intervals for the stage gain and error reduction are [3.44, 4.65] percentage points and [0.65, 0.93] actions. The effect is particularly clear during pair insertion and the last layer.

![Physical connections help identify stage progress and estimate remaining work. The two networks share the same move history and parameter count. Bars use held-out human trajectories.](figures/stages.png){width=96%}

The history-aware graph predicts 26.2% of cross moves and 53.7% of moves during each of the first-two-layer and last-layer groups. Cross move choices are least predictable. Move accuracy is 49.0% for people with a sub-eight-second official personal-best average and 49.3% for those with a known slower average. The test includes 1,588 sub-eight solves, 128 slower solves and 48 without a matched skill measurement. These results describe the recorded cohort.

\newpage

## 8. Data size, augmentation and explanations

![Left: the history-aware graph sees the same number of training presentations, sampled from increasing numbers of distinct human solves. Right: a separate state-only experiment holds two complete passes over the human training fold fixed and increases the number of distinct synthetic pretraining decisions.](figures/data_scale.png){width=96%}

At 10%, 50% and 100% of the real training solves, top-one accuracy was **47.79%, 48.65% and 49.11%**. Each run received 331,776 training presentations. Full human diversity added 1.32 percentage points versus the smallest set (95% athlete bootstrap interval 0.69–1.63). In a separate state-only experiment, exposing the model to all 435,001 synthetic training decisions raised top-one accuracy from **23.83% to 25.57%** and stage accuracy from **71.06% to 72.53%**. Both models saw two full passes over all 283,146 real training decisions. Remaining-work error increased from 7.66 to 8.01 actions under larger synthetic pretraining.

**Structural ablations.** In the matched-budget state-only model, removing same-piece edges dropped top-one accuracy from 12.04% to 10.82%. Dropping synthetic pretraining raised next-move accuracy to 13.5% and lowered stage accuracy to 62.0%. Removing training augmentation raised top-one accuracy to 21.20%. A mirror preserves the puzzle’s mechanics but changes right- and left-handed move preferences. This provides a possible explanation for the cost of enforced symmetries. Averaging 48 predictions at test increased top-one accuracy of the augmented model from 11.33% to 16.99% on the same 2,048 positions.

**Does the graph attend to the next pair?** We ran PyTorch Geometric’s GNNExplainer on 30 held-out pair-insertion decisions. For each, we identified the corner and edge that the human subsequently inserted and checked whether highly ranked graph edges touched those stickers. The state-only model achieved 14.39% overlap versus 14.32% for a uniform choice of edges. The difference interval spans zero. The history model’s top edges reached 11.67%. The stage ablation detects useful graph information, but these explanations do not establish localization of the specific pair. Per-example masks and the target stickers are included. [GNNExplainer](https://proceedings.neurips.cc/paper/2019/hash/d80b7040b773199015de6d3b4293c8ff-Abstract.html)

\newpage

## 9. A complete plan, from the scramble to the last turn

The improved graph planner combines short-cross proposals with move scores from the current grip and from the original frame. This example uses the Indiana Championship 2024 scramble. Start white up and green front. Original scramble:

`L2 D' B' U' R' F2 B' R D2 F U2 F2 R2 D L2 D' B`

| Step | Instruction | Exact moves after the indicated hold |
| --- | ---: | ---: |
| 1 | Hold L on the bottom | `z'` |
| 2 | L cross | `U R' F D' R' D'` |
| 3 | Insert FU pair | `R U R' U' R' U R L' U L` |
| 4 | Insert FD pair | `U2 R U' R' U2 R U' R'` |
| 5 | Insert BD pair | `U2 L U' L' U' B U' B'` |
| 6 | Insert BU pair | `U' B' U B U' B' U' B` |
| 7 | OLL 44 | `U' L U F U' F' L'` |
| 8 | T-perm | `R U R' U' R' F R2 U' R' U' R U R' F' U'` |

The 8 instructions specify all 62 face turns. The fixed-frame and held-grip versions were independently replayed. Pair labels refer to original face colors, and the printed turns follow the grip specified in row one.

**Matched to actual people.** In the original emitted-turn evaluation on 40 official scrambles from 40 different cubers, recorded solutions averaged **54.4 turns** and scored **-1.517** under the independent evaluator. The guided plans averaged **60.8 turns** and scored **-1.678**. The same rule-based baseline averaged **65.7 turns** and scored **-1.812**. In this matched sample the graph improved on its edge-free control by 0.079 units (0.019–0.140). The remaining gap to human moves is visible even when the start is identical.

**Ergonomics.** For the original sticker planner on the 240-start benchmark, minimizing back- and down-face turns over all fixed grips gave **6.51** such turns per graph plan versus **9.95** for the rule baseline. A second measure uses dynamic programming to count the minimum quarter-turn whole-cube reorientations needed to avoid back and down turns, allowing a free initial grip. It fell from **4.70 to 3.22**. The original sticker planner displayed 0.81 initial rotations per solution. This reorientation measure is a proxy: reconstructions rarely identify individual finger movements, and a cuber can execute the same notation using several grips. The repository includes these metrics, explicit source rotations, stage timings and raw move sequences.

The graph and rule-based planners each reach an average 5.99 of the six pre-finish milestones at distinct times before solving. The two-phase solver averages 1.03. This measure counts the cross, four pair insertions, and last-layer orientation.

**Limits of the claim.** This is a full-solution planner for CFOP practice. The graph-guided solutions average roughly three times as many turns as the two-phase solver’s paths. A short instruction list and a fast response do not establish that a person can memorize or execute the plan during inspection. No human timing study was conducted. Physical links consistently help recognize stages. Their contribution to complete plans depends on how search uses the scores. The results cover held-out recordings and sampled official starts on one laptop CPU.

## Reproduce the study

The new experiment directories include training commands, all selected and alternative checkpoints, per-start predictions and complete move sequences. From the human-style planner directory:

```sh
python cubie_relations/full_paths.py --methods v_graph --solve "R U2 F2"
python constrained_policy/solve.py --scramble "R U2 F2"
python restricted_drill/solve.py "R2" --grammar quarter
python restricted_drill/audit.py
```

See `cubie_relations/README.md` for the two-ply model and memory accounting, `restricted_drill/README.md` for the four command sets and seeded replications, `constrained_policy/README.md` for no-backtracking trajectories, and `cross_color/README.md` for recorded human decisions. The complete two-face dataset and its 99,836 reference solutions are in `restricted_drill/dataset/`. The architecture sweeps used the local Apple M1 Pro GPU. CPU references used the same legal moves, target data and evaluation rules within each comparison.

The project README gives the one-command solve, data loaders, CPU training commands, benchmark scripts, all checkpoints, and per-scramble outputs. The executed notebook follows a real held-out scramble through graph construction, inference, search, and an independent replay check. Source attribution travels with each human reconstruction. Data identifying competitions and official results are owned and maintained by the World Cube Association, as of December 8, 2026. [World Cube Association results](https://www.worldcubeassociation.org/export/results)

\newpage

## Implementation notes for reproducing the graph experiments

From the project root, the PyTorch Geometric dataset yields one labeled state at a time. It shares the physical topology across positions and constructs dense one-hot features on access so that training examples do not duplicate a 54-by-54 identity matrix on disk.

```python
from data.pyg_dataset import CubeTrajectoryDataset

turns = CubeTrajectoryDataset("data", source="human", split="test")
example = turns[0]
assert example.x.shape == (54, 60)
assert example.edge_index.shape == (2, 216)
face_edges = example.edge_index[:, example.edge_type == 0]
piece_edges = example.edge_index[:, example.edge_type == 1]
```

A search expansion first generates candidate move sequences. The policy processes the physical states along each sequence as a batch. Its probabilities influence which partial plans survive even though all candidates reach the same type of stage checkpoint. The triplet returned by the prediction interface is used in the search equation.

```python
import sys
import numpy as np
sys.path.insert(0, "model")
from history_policy import open_history_policy, predict_history

net = open_history_policy("model/checkpoints/history_graph.pt")
colors = example.x[:, :6].argmax(1).numpy()[None, :]
previous = np.full((1, 2), 27)  # start-of-sequence marker
move_logits, stage_logits, remaining = predict_history(colors, previous, net)
```

The notebook follows a labeled transition through the original planner, then shows how to build the 20-node piece graph. The command below reproduces the revised worked example. Its JSON contains the fixed-frame solution and the user-facing instructions.

```sh
python search_extension/solve.py "L2 D' B' U' R' F2 B' R D2 F U2 F2 R2 D L2 D' B" --short-cross --json
```

![The improvement from using pieces persists after excluding every board appearing in the training set under rotations. Accuracy is lower within this subset for all three networks.](figures/representation.png){width=83%}

**Further method references.** The comparison implements edge-feature Graph Isomorphism Networks, the second-generation Graph Attention Network, a flat multilayer perceptron, and a Transformer with sticker positions. The explanation experiment uses PyTorch Geometric’s GNNExplainer on the trained graph policy. Source code, case definitions and licenses for candidate generators are included. [Graph Isomorphism Networks](https://openreview.net/forum?id=ryGs6iA5Km) · [Edge-aware variant](https://arxiv.org/abs/1905.12265) · [Graph Attention Network v2](https://arxiv.org/abs/2105.14491) · [PyTorch Geometric](https://pytorch-geometric.readthedocs.io/)
