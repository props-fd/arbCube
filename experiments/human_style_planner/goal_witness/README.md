# Choose the cross color and first pair using six pattern tables

For a scrambled cube there are 24 possible extended crosses, from six cross colors and four adjacent corner–edge pairs. We choose one goal and count a success whenever its exact solution depth equals the minimum over all 24. All seven learned and classical rankers inspect identical five-piece pattern distances for all 18 first moves and their continuations. First-turn neural checkpoint weights are frozen. Each method summarizes its three recommended first turns and the underlying two-turn bounds using the same 41 input scalars. Each chooses among ridge regression and two sizes of histogram gradient-boosted regressor. The calibrators train on 96,000 exact candidate distances from 4,000 scrambles. Selection uses 640 separate scrambles with optimal-goal accuracy, mean regret and mean squared error as successive criteria.

| Frozen move ranker and calibrated goal selection | Shortest goals on 1,600 competition starts | Shortest goals on 240 separate competition starts |
|---|---:|---:|
| Tuned classical pattern-distance rule | 1,600 | 239 |
| Calibrated classical pattern statistics | 1,599 | 239 |
| Flat multilayer perceptron | 1,599 | 238 |
| First-turn-shared multilayer perceptron | 1,599 | 239 |
| Continuation-shared multilayer perceptron | 1,599 | 238 |
| Rewired message-passing graph neural network | 1,600 | 238 |
| Pattern–Turn Message-Passing Graph Neural Network | 1,599 | 239 |

The graph and classical calibrator tie on 240 starts. On the larger panel the graph misses one opening by one move. The paired graph-minus-classical difference is −0.06 percentage points, with a 95% competition-bootstrap interval of [−0.19, 0.00]. Even a direct classical rule ranking goals by the two-turn bounds and breaking ties by mean pattern distance chooses 1,598/1,600 and 238/240 shortest goals. These observations make a graph advantage difficult to establish for selecting the color and pair when all six pattern databases are available. Among the 1,445 large-panel scrambles with all 24 target projections absent from both encoder and calibrator training and validation, the graph chooses 1,444 shortest goals and the classical calibrator chooses 1,445. [All paired comparisons](results/goal_selection.json) · [Overlap and path audit](results/audit.json)

All nine choices, including the fixed-goal and exact-oracle controls, produced complete legal solutions on the independent 240-scramble panel. We replayed 2,160 method–scramble decisions across 685 scramble–goal pairs, yielding 684 distinct scramble–sequence pairs. Graph-selected goals produced 52.84 full turns on average, compared with 53.03 for the calibrated tuned classical rule. The paired difference was −0.19 turns [−0.64, 0.25]. Full-cube continuation uses the common planner. Only the selected extended-cross prefix is certified shortest. [Full move sequences](results/full_plans.jsonl) · [Verified full-solve summary](results/full_summary.json)

## Solve a scramble

From the human-style planner directory, run either chooser on any sequence of standard 3×3 face turns. The first run builds and caches the six pattern tables (47.8 MB). The command uses the shipped calibrator and returns the cross face, pair edge and corner, shortest prefix for this goal, full move sequence, and a sticker-replay verification flag. The empty scramble `--solve ""` returns zero turns.

```sh
python goal_witness/solve.py --method graph --solve "L2 D' B' U' R' F2 B' R D2 F U2 F2 R2 D L2 D' B"
python goal_witness/solve.py --method classical --solve "L2 D' B' U' R' F2 B' R D2 F U2 F2 R2 D L2 D' B"
```

## Reproduce the experiment

Run from the human-style planner directory with the goal-choice split cache and the five-piece pattern cache.

```sh
python goal_choice/goals.py --cache /tmp/xcross-goals
python goal_witness/candidates.py --goals /tmp/xcross-goals --cache /tmp/xcross-five --output /tmp/xcross-goal-features --device mps
python goal_witness/calibrate.py --goals /tmp/xcross-goals --cache /tmp/xcross-goal-features
python goal_witness/replay.py
python goal_witness/checks.py --goals /tmp/xcross-goals --five /tmp/xcross-five --features /tmp/xcross-goal-features
```
