# Compact cubie-interaction models for the extended cross

Given an ordinary scrambled 3×3 cube, predict a first turn that begins a shortest solution to the down cross and the front-right corner–edge pair. Multiple first turns can be correct. We also roll out recommenders for up to 16 turns without repeating a projected state or following a turn with another turn of the same face. A separate exact opening search certifies the shortest extended cross, after which the existing stage solver solves the remaining stickers.

## A state value learned on cubies, pairs and triples

We build six single-piece, 15 two-piece and 20 three-piece distance tables by reverse breadth-first search. They occupy 285,264 bytes. A pattern records the exact number of turns to solve its indicated pieces while disregarding the rest. An edge or corner has 24 possible poses. Each learned value model estimates the additional turns needed beyond the largest three-piece distance. Training chooses among seven possible residual values by cross-entropy. For ranking, we add the predicted expected residual to the lower bound and choose a successor with the least estimated distance.

The **Cubie Interaction Value Graph Neural Network** has six physical cubie nodes, 15 pair nodes, and 20 triple nodes. Pair features measure how many additional turns its two pieces require beyond the harder single piece, as well as how many face layers these two cubies currently share. Triple features measure excess distance beyond the hardest of the three constituent pairs. Pair and triple nodes send messages to their member cubies, after which newly updated cubie and pair embeddings return to their incident triples. The pose, role identity and exact distances are available to both the graph and multilayer perceptron. The hidden width is 24. The graph has 32,359 learned parameters and its tables, parameters and numeric buffers occupy 424,368 bytes (plus the common cube turn transition array). The perceptron has 30,343 parameters and occupies 416,304 bytes. These figures exclude software runtime and temporary inference arrays. The rewired graph shuffles the cubie memberships of pair and triple nodes while preserving incidence degrees. The same static pose and pairwise conflict measurements remain available. The pooled factor control embeds all node features independently and uses the same readout. [Memory accounting](results/value_capacity.json)

We trained on 599,999 distinct projected states, comprising 199,999 archived random-walk states plus 400,000 newly sampled uniform legal positions. Each value model saw the same 96,000 shuffled examples per epoch for 15 epochs and used the checkpoint with lowest validation cross-entropy on 4,000 separate states. Uniform sampling assigns five distinct edge locations, five independent edge flips, and one independent oriented corner. Other cube pieces absorb orientation and parity constraints. All seven state splits are mutually disjoint, including 12,000 freshly generated uniform test states and both competition panels. The held-out uniform sample was assembled before generating additional training states. A separately trained histogram gradient-boosted regression tree uses all 599,999 labels. [Data and geometry audit](results/audit.json)

## First turns

| Fixed-goal method | Competition starts (6,492) | Fresh uniform states (12,000) |
|---|---:|---:|
| One-ply maximum / mean pattern rule | 52.13% | 51.51% |
| One-ply gradient-boosted value tree | 56.81% | 55.58% |
| One-ply multilayer perceptron | 55.50% | 53.13% |
| One-ply pooled independent factors | 59.18% | 57.86% |
| One-ply retrained rewired value graph | 59.21% | 58.18% |
| **One-ply Cubie Interaction Value Graph Neural Network** | **60.30%** | **58.95%** |
| Two-ply maximum / mean pattern rule | 57.52% | 57.40% |
| Three-ply maximum / mean pattern rule | 63.91% | 63.55% |
| Two-ply gradient-boosted value tree | 64.45% | 64.33% |
| Two-ply multilayer perceptron | 64.16% | 63.49% |
| Two-ply retrained rewired value graph | 65.80% | 64.77% |
| Two-ply pooled independent factors | 65.79% | 64.62% |
| **Two-ply Cubie Interaction Value Graph Neural Network** | **66.67%** | **65.83%** |

With one-ply inference, physical incidence improved on retrained rewiring by 1.09 percentage points [0.29, 1.88] on official positions and by 0.77 [0.19, 1.33] on fresh states. Differences from the multilayer perceptron were 4.81 [3.64, 5.94] and 5.82 [4.93, 6.65]. The two-ply version evaluates 18 children and 270 grandchildren. Each model chooses its own continuation-score blend on validation. The 6,492-position intervals use 5,000 paired bootstrap samples of competitions. The six five-piece tables alone in the larger system occupy 47,775,744 bytes and its graph reached 97.52% on the same competition panel. At two plies the physical graph exceeded the comparably sized perceptron by 2.51 points [1.48, 3.54], the validation-tuned tree by 2.22 [1.27, 3.19], and matched rewiring by 0.86 [0.11, 1.65] on official positions. On the independent uniform panel, the corresponding differences were 2.34 [1.60, 3.11], 1.50 [0.79, 2.20] and 1.07 [0.49, 1.62]. [All two-ply comparisons](results/backup_comparisons.json) · [One-ply paired results](results/values.json) · [Two-ply results](results/backup_value.json) · [Boosted control](results/backup_classical.json)

## Greedy opening trajectories and complete cube solutions

Of 1,600 sampled competition scrambles, the one-ply graph reached the exact shortest extended cross on 392 (24.50%), compared with 312 (19.50%) for its one-ply perceptron, 353 (22.06%) for its one-ply boosted tree, 160 (10.00%) for the one-ply pattern rule and 422 (26.38%) for the two-ply pattern rule. Graph minus perceptron was 5.00 points [2.87, 7.18], and graph minus tree was 2.44 [0.31, 4.52]. The graph solved 1,498 extended crosses within 16 turns, versus 1,519 for the perceptron and 1,514 for the tree. Separate accuracies for a shortest opening and an opening of any length expose this tradeoff. [Rollout statistics](results/trajectories.json) · [Per-scramble moves](results/trajectory_extra.npz)

A downstream two-ply rollout used 1,000 official boards. Whenever a legal goal is visible within its lookahead horizon, every method commits to the shortest visible finish. The graph completed 1,000/1,000 openings in 16 turns, and 456 were shortest. The two-ply multilayer perceptron finished 999, with 436 shortest (graph advantage 2.00 points [−0.89, 4.87]). A validation-tuned two-ply tree finished 1,000, with 418 shortest (3.80 points [0.90, 6.65]). The optimized two-ply maximum/mean rule achieved 265 shortest (19.10 points [15.83, 22.45]). A further classical control searched one extra ply and explicitly checked all goals within three turns. It achieved 475 shortest openings, compared with 456 for the graph, a difference of −1.90 points [−5.25, 1.49]. The graph chose 90 shortest sequences on the smaller 240-board panel, compared with 95 for the perceptron and 56 for the two-ply pattern rule. With one marked exact-search fallback among the 240 graph runs, all resulting full cube sequences solved the cube and averaged 55.60 turns. [Paired trajectory outcomes](results/backup_trajectories.json) · [Additional classical controls](results/strong_trajectory.json) · [Full graph and baseline moves](results/backup_greedy_full.jsonl) · [Three example openings](results/examples.json)

With ordinary iterative-deepening exact opening search on the independent 240 competition starts, both one-ply value methods certified a shortest extended cross and completed all 240 cubes. The graph averaged 366.6 search expansions versus 432.3 for the perceptron. Mean full solution lengths were 55.03 and 54.70 turns, respectively. For greedy policies we also archive the full resulting sticker sequence, with a marked exact-search fallback from the original scramble whenever the selected policy failed within 16 turns. [Exact search statistics](results/value_full_summary.json) · [Full moves](results/value_full_plans.jsonl) · [Greedy plans with marked fallback](results/greedy_full.jsonl)

## Architecture development

A separate test learned the first turn directly from cubie poses, overlapping triple patterns and the next two moves. One variant routed each triple's expected improvement to its actual pieces and returned their messages. A second graph assigned a typed edge to each possible continuation according to whether that turn helps, preserves, or hurts a triple. Move-shared multilayer perceptrons got the identical inputs. The direct rankers beat a hand-tuned compact pattern rule and a validation-selected 387,072-byte mixed bank composed of one four-piece table and four complementary three-piece tables. They did not demonstrate a consistent advantage over the best shared perceptron. The learned state value above improves on a matched perceptron across both evaluation distributions. [Direct rankers](results/score.json) · [Mixed-bank comparison](results/mixed.json)

## Run

Run from the human-style planner directory. The labels path points to the generated fixed-cross labels from the pattern-witness experiment. The compact feature cache is generated locally. The live complete-solve entry point loads its stored checkpoint, builds the small lookup tables and verifies the final stickers. Node.js is required by the full stage planner.

```sh
python cubie_relations/full_paths.py --methods v_graph --solve "F R2 L U' R B2 D"
python cubie_relations/observations.py --cache /tmp/xcross-compact --labels /tmp/xcross-five
python cubie_relations/packing.py --cache /tmp/xcross-compact --labels /tmp/xcross-five
python cubie_relations/value_observations.py --cache /tmp/xcross-compact --labels /tmp/xcross-five --n 400000
python cubie_relations/values.py --cache /tmp/xcross-compact --labels /tmp/xcross-five --mode v_graph v_rewired v_factor --device mps
python cubie_relations/values.py --cache /tmp/xcross-compact --labels /tmp/xcross-five --mode v_mlp --device cpu
python cubie_relations/evaluate_values.py --cache /tmp/xcross-compact --labels /tmp/xcross-five
python cubie_relations/backup_values.py --cache /tmp/xcross-compact --labels /tmp/xcross-five --device mps
python cubie_relations/backup_values.py --cache /tmp/xcross-compact --labels /tmp/xcross-five --device mps --mode v_rewired v_factor --tag topology
python cubie_relations/backup_classical.py --cache /tmp/xcross-compact --labels /tmp/xcross-five
python cubie_relations/value_capacity.py
```

For the direct-action and classical comparisons, run the following commands after generating observations. The move scorer fits draw 32,000 of 199,999 states per epoch for 14 epochs. All fixed-width comparisons share seed 972 and data order.

```sh
python cubie_relations/classical.py --cache /tmp/xcross-compact --labels /tmp/xcross-five
python cubie_relations/memory_classic.py --cache /tmp/xcross-compact --labels /tmp/xcross-five
python cubie_relations/depth_budget.py --cache /tmp/xcross-compact --labels /tmp/xcross-five
python cubie_relations/train_relations.py --cache /tmp/xcross-compact --labels /tmp/xcross-five --mode graph rewired no_incidence --width 16 32 --batch 512 --device mps
python cubie_relations/train_relations.py --cache /tmp/xcross-compact --labels /tmp/xcross-five --mode shared flat --width 16 32 --batch 512
python cubie_relations/train_relations.py --cache /tmp/xcross-compact --labels /tmp/xcross-five --mode conflict_graph conflict_rewired conflict_factor --width 16 --batch 512 --device mps
python cubie_relations/train_relations.py --cache /tmp/xcross-compact --labels /tmp/xcross-five --mode conflict_mlp conflict_flat --width 16 32 --batch 512
python cubie_relations/evaluate_relations.py --cache /tmp/xcross-compact --labels /tmp/xcross-five
python cubie_relations/compare_backups.py --cache /tmp/xcross-compact --labels /tmp/xcross-five
python cubie_relations/trajectories.py --cache /tmp/xcross-compact --labels /tmp/xcross-five --device mps
python cubie_relations/trajectories.py --cache /tmp/xcross-compact --labels /tmp/xcross-five --backup --parts extra official --n 1000 --device mps
python cubie_relations/trajectory_baselines.py --labels /tmp/xcross-five
python cubie_relations/full_paths.py --labels /tmp/xcross-five --methods graph classical shared
python cubie_relations/full_paths.py --labels /tmp/xcross-five --methods v_graph v_mlp --prefix value_
python cubie_relations/greedy_full.py
python cubie_relations/greedy_full.py --prefix backup_
python cubie_relations/path_examples.py
python cubie_relations/audit_relations.py --cache /tmp/xcross-compact --labels /tmp/xcross-five
```
