# Do trained graph messages carry across cube dimension?

The 3D source encoder computes a vector for each cubie slot using four rounds of messages. On the genuine 5D cubie graph, a fresh move readout fitted to these frozen vectors solved 71 and 73 of 128 scrambles in two runs. The same readout procedure on random frozen encoders solved 52 and 53. Disrupting the target graph reduced the 3D encoder’s advantage over the random encoder by **11.3 percentage points** (95% paired interval 3.5 to 19.1). On 4D puzzles the corresponding difference was **6.25 points** (0.4 to 12.1). [Paired estimates and complete cell counts](results/summary.json)

## What the comparison isolates

The source cubie graph has one node per visible slot and three kinds of inter-node messages. Each slot exchanges information with geometrically adjacent slots, receives the representation of the home slot of its current piece, and aggregates messages traveling in the reverse direction. The 3D model learned a different linear map for each relation at each layer. Its graph and solver also use known puzzle geometry.

We transferred the frozen encoder from the archived 3D checkpoint to new graphs with 80 nodes in 4D or 242 in 5D. We discarded its original policy and value heads. Every fitted target head received the same four physical quantities per turn, describing gains and losses in home distance and sticker agreement. Encoder conditions additionally let the head weight each per-cubie change according to 128 frozen embedding coordinates. The raw-node condition used the nine original node attributes in place of embeddings. The physical condition used the four change quantities alone.

For each target dimension and each of two seeds, we fitted the fresh linear heads on the same 1,024 distinct target endpoints and inverse-final-move labels. We used the same head family, normalization, regularization and optimizer. We then ran width-four beam search from the sticker state of each of 128 common six-turn scrambles, with an eight-turn cap. All six-turn starts have at least one incorrectly placed sticker belonging to every axis. Such positions cannot be solved using only a lower-dimensional coordinate subset. Independent forward replay checked every reported solution. [Prespecified protocol](protocol.md)

## Full-puzzle outcomes

Each pair gives successes out of the same 128 starts under two target training samples and seeds. The learned conditions share one 3D checkpoint. No 4D or 5D gradient reached its encoder weights.

| Frozen slot representation and target graph | 4D | 5D |
|---|---:|---:|
| 3D-trained encoder, correct graph | 68 / 69 | 71 / 73 |
| 3D-trained encoder, rewired graph | 57 / 51 | 43 / 44 |
| Random encoder, correct graph | 59 / 64 | 52 / 53 |
| Random encoder, rewired graph | 56 / 54 | 34 / 43 |
| Unencoded cubie attributes | 54 / 52 | 43 / 45 |
| Physical change quantities alone | 47 / 44 | 31 / 32 |

For rewiring, we permuted static adjacency endpoints within groups of matching cubie type, degree and fixedness. We independently reassigned which slot owns each outgoing home edge within the same groups. We preserved the multilayer network, node features, static degrees, dynamic destination counts, true move permutations and all physical inputs. Every rewired condition fitted its own head on exactly the same rewiring it saw during testing.

| Paired difference in full solves | 4D, percentage points (95% interval) | 5D, percentage points (95% interval) |
|---|---:|---:|
| 3D versus random encoder, correct graph | +5.5 (1.2, 10.2) | +15.2 (9.4, 21.5) |
| 3D encoder, correct versus rewired | +11.3 (5.5, 17.6) | +22.3 (15.2, 29.3) |
| Random encoder, correct versus rewired | +5.1 (0.8, 9.8) | +10.9 (5.5, 16.8) |
| Extra benefit of correct graph after 3D training | **+6.25 (0.4, 12.1)** | **+11.3 (3.5, 19.1)** |

The final row subtracts the preceding two correct-versus-rewired contrasts. Even random message passing makes the true graph useful. Pretraining increased how much a target readout could extract specifically from correct relational connectivity. Intervals resample the 128 paired puzzles and keep both seeds together. They condition on this 3D checkpoint and two target fits. The 4D interaction’s lower endpoint is close to zero.

## Which learned weight goes with which edge?

A secondary parameter intervention kept the real graph and every numerical encoder weight. In all four layers, we routed the learned home transform to adjacent slots, the reverse-home transform to the home branch, and the static transform to the reverse-home branch. The self transform, residual and layer normalization stayed in their original roles. We refitted the readouts in each condition so that the heads could accommodate the modified embeddings. We specified this intervention after seeing the primary 4D counts and the first 5D fit, and used the same test suite. [Secondary intervention protocol](relation_protocol.md)

| Assignment of weights to relations | 4D solves, two seeds | 5D solves, two seeds |
|---|---:|---:|
| 3D-trained, original assignment | 68 / 69 | 71 / 73 |
| 3D-trained, cycled assignment | 60 / 65 | 57 / 61 |
| Random, original assignment | 59 / 64 | 52 / 53 |
| Random, cycled assignment | 61 / 58 | 48 / 54 |

In 5D the original assignment gained **10.2 points** for pretrained weights (4.7 to 15.6) and **1.2 points** for random weights (−2.0 to 4.3). The difference between these effects was **9.0 points** (3.5 to 14.8). The learned assignment of transformations to edge types therefore contributed to the 5D result under this readout. In 4D the corresponding interaction was 3.1 points (−2.0 to 8.6). The intervention cycles all three branches jointly, so its effect cannot be attributed to one edge type.

## An independent 5D replication

We froze both encoders, each graph intervention, all fitted readouts and the search budget. We then generated 128 new six-turn 5D scrambles, excluding training and earlier evaluation endpoints. The intact 3D encoder solved 80 and 76 cases across the two fits (60.9% mean). With rewired relations it solved 53 and 53. The random encoder solved 53 and 63 on the real graph and 48 and 50 on the rewired graph. The extra benefit of correct edges from 3D training replicated at **+12.5 percentage points**. The paired 95% interval was 5.1 to 19.9; the Bonferroni-adjusted 97.5% interval across the two co-primary tests was **3.9 to 21.1**.

The second co-primary result concerned the assignment of learned transforms to edge roles. The cycled pretrained encoder solved 67 and 73 cases, while the cycled random encoder solved 57 and 62. The additional role-assignment effect from pretraining was +7.4 points. Its paired 95% interval was 0.0 to 15.2 and its adjusted interval was **−1.2 to 16.0**, leaving the parameter-role interaction inconclusive on the confirmation suite. The fresh suite yielded 735 complete solutions across 1,536 attempts, all independently replayed. [Fixed confirmation design](replication_protocol.md) · [Confirmation results](results/replication_summary.json) · [Complete fresh 5D paths, seed 281](results/replication_paths_5d_seed281.jsonl) · [Seed 367](results/replication_paths_5d_seed367.jsonl)

![Full-puzzle solve rates for intact and rewired target graphs and the measured interaction with 3D training](results/encoder_transfer.png)

*Left: original 4D and 5D cohorts, mean over two fitted readouts. Right: extra effect of correct edges on a 3D-trained encoder compared with random encoders. Each point uses 128 paired states and carries a 95% paired bootstrap interval.*

## A complete 5D solution

The 3D encoder with the seed-281 5D readout solved case 3 from its 810 sticker colors. In the same seed, the source-rewired, random-intact, raw-node and geometry-only controls exhausted the beam budget. This example is selected from the successes.

| Sequence | All moves in order |
|---|---|
| Scramble from solved | `eCd eAC CBd bDe aDe bDe` |
| Return sequence generated from the scrambled state | `aDE bDe bDe CBD eAc eCD` |

The first letter identifies the signed turning layer and the other two letters identify the directed rotation plane. Apply each token from left to right. Across the primary and secondary comparisons, independent replay verified **919 full 4D solutions and 784 full 5D solutions across 4,096 attempts**. The 256 starts repeat across conditions. [4D paths, seed 281](results/paths_4d_seed281.jsonl) · [5D paths, seed 281](results/paths_5d_seed281.jsonl) · [5D paths, seed 367](results/paths_5d_seed367.jsonl)

## Reproduce or solve from a new state

From this directory, set `archive` to the repository’s `cubetransfer.zip` and `study` to its existing `experiments/dimension_transfer` directory. The scripts take the sibling `../cases.jsonl` by default. Python, CPU PyTorch and NumPy suffice.

```sh
python transfer.py --archive "$archive" --study "$study"
python relation.py --archive "$archive" --study "$study"
python summarize.py --include-relation
python replicate.py --archive "$archive" --study "$study"
python plot.py
python replay.py --archive "$archive" --study "$study"
python solve.py --archive "$archive" --study "$study" --dimension 5 \
  --scramble 'eCd eAC CBd bDe aDe bDe'
```

The solver loads the shipped readout. It also accepts `--state` with the sticker string for a target puzzle and `--mode` for each experimental condition. The returned JSON identifies successful searches and prints every turn. The training records, readout weights, all test returns and the simulator/checkpoint digests are in the results folder. The target heads learned from shallow inverse walks. These results concern complete solutions on short scrambles in this quarter-turn puzzle family.
