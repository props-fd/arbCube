# Predict cubie priorities once, then solve the whole 4D puzzle

On 384 fresh four-dimensional scrambles, a GNN trained only on the ordinary 3D puzzle solved **284**, compared with **207** for summed exact single-cubie pattern distances, **203** for a validation-tuned classical rule, and **261** for a 3D-trained model with the same weights' shapes and no inter-piece messages. A post-confirmation stress test on the same starts gave **264** solves for a larger pair-pattern heuristic and **357** for a classical orientation-frame heuristic. The orientation heuristic also ran faster than the cached GNN. All methods received the entire scrambled sticker state. All returned words were replayed to the completely solved puzzle.

## Why cache the graph model?

Classical pattern databases store the minimum moves required to solve parts of a puzzle. For each visible cubie in the *target* puzzle, reverse breadth-first search computes the exact distance to every reachable oriented placement of its labeled stickers. The 4D tables contain 10,376 reachable entries. One move changes multiple pieces, so summing their individual distances can overestimate the full distance. It often gives a useful search ranking. Korf used larger pattern abstractions and admissible bounds for optimal search on the ordinary 3D cube. Our feasibility searches use a beam that can discard the optimal path. [Korf, AAAI 1997](https://cdn.aaai.org/AAAI/1997/AAAI97-109.pdf)

Our graph has one node per cubie identity, two mean-aggregation relations and a self channel. Edges connect the neighbors in the solved puzzle and, separately, the cubies that neighbor one another in the *scrambled* puzzle. Eight per-piece features describe type, initial oriented pattern distance, coordinate displacement, sticker correctness and several solved/displaced indicators. A shared 16-dimensional hidden layer uses messages from both graphs to predict two positive coefficients per piece. For the entire search, candidate successors are scored by summing the weighted individual distances and squared distances. The model runs once per scramble. All subsequent evaluations use lookup and addition, just like the classical method. The matched node-only model feeds its own hidden vector through both neighborhood channels.

Train on 4,096 distinct generating walks of lengths six to twelve. For each walk, pick a random prefix and teach the weights calculated at the final scrambled state to rank the move that undoes the prefix’s last turn. The prefix is used to construct a training target. Test-time search starts from the final stickers and never receives a generating history. Select a training epoch on 512 distinct walks. The zero-shot model learns its functions on 3D graphs with 26 pieces, then applies them unchanged to the 80-piece 4D graph. The target’s classical transition rules, single-cubie pattern tables and goal perimeter are available to every method.

## Held-out confirmation

All 384 test scrambles implicate all four axes, with 128 starts each at generating lengths six, eight and ten. A shared width-32 beam checks successors against the same 72,665-state reverse BFS ball of radius three. The limit is 12 outer-layer quarter turns. Twelve classical heuristics were considered on a separate 72-case validation set. They vary the relevance of initially displaced pieces, cover equal contributions by piece type and use either absolute or squared distance. The selected heuristic divides each piece’s squared successor distance by one plus its initial distance. Standard sum and squared sum are shown as additional fixed controls.

| Scorer | Six turns | Eight turns | Ten turns | Whole solves / 384 | Search CPU seconds |
|---|---:|---:|---:|---:|---:|
| Classical, summed exact pattern distances | 116 | 67 | 24 | 207 | 5.31 |
| Classical, squared exact pattern distances | 110 | 53 | 19 | 182 | 5.66 |
| Classical, validation-tuned cubie weights | 116 | 64 | 23 | 203 | 5.23 |
| 3D-trained model, self messages only | 125 | 92 | 44 | 261 | 4.38 |
| **3D-trained GNN, two neighborhood relations** | **124** | **102** | **58** | **284** | **4.08** |
| 4D-trained model, self messages only | 124 | 97 | 49 | 270 | 4.09 |
| 4D-trained GNN, two neighborhood relations | 126 | 103 | 59 | 288 | 4.13 |
| Classical, 276 joint oriented two-piece PDBs, squared sum | 120 | 95 | 49 | 264 | 11.60 |
| Classical, fixed orientation-frame/contact score | 127 | 126 | 104 | 357 | 2.49 |
| Classical, validation-selected local orientation-frame score | 128 | 126 | 104 | 358 | 2.49 |

![Verified completions and single-thread CPU time by training source and scramble length](results/cached_pdb_transfer.png)

The 3D-trained graph model gained 21.1 percentage points over the tuned classical rule (paired 97.5% bootstrap interval +16.4 to +25.8) and 6.0 over its source-trained node-only control (+2.3 to +9.6). The advance comes from both learned weighting and inter-piece messages. On six-turn starts the node-only model won one more case. On ten-turn starts graph messages accounted for 14 extra solves. A graph trained on 4D gave gains of 22.1 points over the tuned classical rule (+17.4 to +27.1) and 4.7 over its node-only control (+2.3 to +7.3), the two prespecified target-model comparisons. Intervals resample whole puzzles within generating length and condition on one training seed per model. This was one independent confirmation set after an initial 192-case pilot. [Confirmation design](cache_confirmation.md) · [Training and pilot](cached_protocol.md) · [Every complete test word](results/cache_confirmation_test.jsonl)

The tuned classical rule also received a compute-matched width, chosen by validation solve count from settings costing at most the target GNN’s measured CPU. It selected width 24 and solved 192 at 4.24 seconds. The 3D and 4D GNNs expanded 59,076 and 58,002 parent states respectively, against 77,999 for the tuned width-32 rule. These are single-machine process CPU measurements, including initial graph evaluation and per-query cost tables. They exclude training, dataset construction and common one-time puzzle preprocessing. They do not measure optimized production solver throughput.

**Stronger classical stress tests.** Keeping the same starts, width, goal database and depth cap, we evaluated all 276 unordered pairs of the 24 oriented two-sticker pieces. The difference in favor of the 3D-trained graph was 5.2 points (paired 95% interval +1.3 to +9.1). We also scored candidate moves by the observed orientation frames of corners and edge midpoints and their agreement across contacts, using the independently developed hand rule in the companion study. It solved 357 at 2.49 seconds, 73 more than the 3D-trained GNN (paired difference −19.0 points, −23.2 to −14.8). The graph model beats individual and pair pattern-distance search in this study. The orientation baseline reveals substantially more useful information for this scramble distribution. [Stress-test design](frame_stress_protocol.md) · [All stress-test full paths](results/frame_stress_test.jsonl) · [Frame method](../bonds/protocol.md)

**Complete 4D example, confirmation case 260.** The 3D-trained model found the second word using only the 216 scrambled colors. All moves in both sequences refer to a fixed frame.

| | Quarter turns |
|---|---|
| Scramble | `dAB dBc dAB CAb bAC bAD CAB aBD bAc aCD` |
| Full solution | `aCd bAC aBd CAb bAd bAc CAB dAC dBc dBc` |

## Where repeated neural evaluation loses

We also compared the previously fitted 3D cubie encoder plus its target-trained readout to genuine classical search. Under a width-four beam and a two-turn goal table, its mixture with the 5D squared-distance pattern heuristic solved 88/192, compared with 63 for the classical baseline and 62 for the GNN alone. A width-64 sticker beam, chosen on validation within the mixture’s 5D CPU allowance, solved 134/192 at 14.89 seconds, while the hybrid solved 88 at 15.54 seconds. On fresh 4D starts with the larger radius-three goal ball, a width-32 summed-pattern beam solved 105/192 at 3.10 seconds versus 65/192 in 3.96 seconds for a width-four GNN. Expensive repeated neural evaluation gains less from a fixed node budget when a cheaper classical solver can spend time expanding wider frontiers. These comparisons motivated the cached experiment. [Initial design](protocol.md) · [Stronger classical controls](strong_protocol.md) · [All paired estimates](results/summary.json)

## Reproduce

Use the arbCube checkout containing the sibling dimension_transfer and graph_transfer studies. The recorded run used CPU PyTorch, NumPy, Python 3.10 and Matplotlib. From this experiment directory, set the repository path and run the standalone solver. Set `--state` to any saved sticker string to solve from that position directly.

```sh
root=/path/to/arbCube
python solve_cached.py --root "$root" --scramble 'dAB dBc dAB CAb bAC bAD CAB aBD bAc aCD'
```

To rebuild the evidence, run these commands from this directory. The confirmation run reconstructs the 3D-trained models; the 4D-trained model comes from the pilot step. The summary replays each held-out success from the raw move tokens and its initial sticker state. Machine timing changes can alter the width selected by a time-matched validation calibration.

```sh
python benchmark.py --root "$root" --dimension 4
python benchmark.py --root "$root" --dimension 5
python perimeter3.py --root "$root"
python time_budget.py --root "$root" --dimension 5
python cached.py --root "$root"
python cache_confirm.py --root "$root"
python frame_stress.py --root "$root"
python summarize.py --root "$root"
python cache_plot.py
```
