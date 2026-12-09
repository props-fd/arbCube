# Learning which turns repair a four-dimensional cube

On a scrambled cube, two nearby pieces can be far from home yet still fit together perfectly. An effective turn may preserve that pair while repairing other contacts. We trained a graph model to recognize these changes and used it to choose which turns a classical solver tries first.

**The practical result.** In a fresh test of 384 four-dimensional puzzles, the compact model trained on 4D solved **353** under a 15 ms CPU deadline per puzzle. The same model trained only on ordinary 3D cubes solved **332**. The classical contact heuristic selected on validation solved **298**. All three used the same width-32 search, legal moves, exact finishing table and deadline. The 3D model gained **8.9 percentage points** over the classical rule (97.5% paired interval +3.9 to +13.5). The 4D model gained **14.3 points** (+10.4 to +18.5). [Locked comparison and individual outcomes](bonds/results/replication_summary.json)

![The corner and edge-midpoint contact graph of the tesseract](figures/contact-graph.png)

*Figure 1. The two projected cubes are opposite sides of the tesseract. Squares denote edge midpoints. For a candidate face turn, the model examines local contacts crossing the boundary of the moving layer. The search still moves all 216 stickers.*

**Why focus on 4D?** With side length three and fixed-frame, outer-layer, single-plane quarter turns, the ordinary cube has 12 legal moves. The four-dimensional cube has 48 and 216 stickers. The five-dimensional cube has 120 and 810 stickers. The smaller 4D branching factor lets us compare several classical algorithms, certify shortest solutions, and repeat CPU measurements on many more puzzles. All the main 4D starts displaced sticker colors from every axis.

[Run a full solve](REPRODUCE.md) · [Full held-out solution sequences](full-4d-solutions.zip)

<!-- page -->

## What does the graph learn?

Each corner and edge-midpoint cubie has enough labeled sticker directions to recover its orientation. In 4D, three known directions determine the fourth because a legal rotation preserves orientation. We represent the state of each such cubie by a signed rotation. An exact lookup gives the number of planar quarter turns between two orientations. That ingredient comes from geometry.

**Classical contact scoring** rewards a candidate move when it reduces the orientation discrepancy between nearby pieces or restores their agreement. We tested different weightings of individual pieces, direct neighbors and two-hop neighbors. A separate family of classical baselines uses pattern databases: exact distances to solve subsets of the pieces. Both are usable solvers without any fitted network weights. Pattern-database-guided IDA* has a long history on the ordinary cube. [Korf, AAAI 1997](https://ai.dmi.unibas.ch/_files/teaching/fs24/ai/material/ai-b09-korf-aaai1997.pdf)

**Learned contact scoring** uses messages on the same graph. Each cubie counts its aligned neighbors. For each candidate turn, a contact sends its change in orientation discrepancy and a bin describing how well its endpoints agree with their other neighbors. The compact model fits a scalar message for each combination, then adds the messages at the candidate move. It is equivalent to linear softmax regression on pooled graph-message counts. We also tested a neural network with an eight-channel nonlinear readout. Training used 8,192 walks in each source dimension and 1,024 disjoint source validation states. The 3D-only model transfers its message values from 20 frame-determined cubies in 3D to 48 in 4D. The search sees only the scrambled colors. [Graph construction and training](bonds/README.md)

![Search work, time, and budget-limited full solutions](figures/outcomes.png)

*Figure 2. A and B show optimal 4D search on 1,024 six- and seven-turn scrambles. C shows full solves on a separate, harder cohort. Each panel uses the classical rule selected on separate validation puzzles for that search procedure. We also tested the strongest hand rule in hindsight.*

<!-- page -->

## Complete solves under a common deadline

Each row contains 128 independently generated test endpoints. Generating length bounds optimal distance from above. All methods can use the same radius-three goal table, which contains 72,665 states. Training and one-time table construction are outside the 15 ms allowance. State decoding, scoring, beam management and goal lookup are inside it. Every accepted solution was replayed on the original full state. [Timing protocol](bonds/replication_protocol.md)

| Scramble length | Classical contacts | Compact graph, 3D training | Compact graph, 4D training |
|---|---:|---:|---:|
| 8 turns | 121 | 123 | 125 |
| 10 turns | 106 | 117 | 121 |
| 12 turns | 71 | 92 | 107 |
| **Total / 384** | **298** | **332** | **353** |

The nonlinear 4D GNN solved **337/384**, a 10.2-point gain over the same classical rule (97.5% interval +6.3 to +14.1). The nonlinear 3D variant solved **303/384**, an inconclusive difference. Removing the first pass that reports surrounding agreement left the compact 4D model at **348/384**; the paired interval for the five-puzzle difference included zero. Pairwise orientation changes carry most of the benefit here. A model restricted to individual pieces solved **46/384**. An earlier, full-size GNN also had an inconclusive advantage under the 15 ms limit. Compact execution mattered. [All tested variants and controls](bonds/README.md)

**A check against alternative hand rules.** We repeated the timings for all four hand-scored contact families on these same 384 starts. Their best result was 299. The 3D-trained compact model solved 333 and the 4D-trained one solved 352 in this repeat. The paired 97.5% intervals for the advantage, reselecting the best classical family in each resample, were +3.9 to +12.8 and +9.6 to +16.9 percentage points. [Classical stress test](bonds/results/alternative_hand.json)

**A complete twelve-turn 4D example.** The 3D-trained compact scorer used the sequence below. For each token, the first signed letter specifies the outer layer, and the next two specify the direction of the quarter turn. Uppercase denotes the positive axis, lowercase the negative. A second implementation replayed every turn and verified all 216 stickers.

| | Ordered turns |
|---|---|
| Scramble | `bCD cAd DBc bAC BAD DAc BAc BAD CAb DAB ABD cAD` |
| Solution | `cAd ABd CAB DAb BAC BCd DAC BAd bAc DBC cAD bCd` |

[Case 6 in the twelve-turn stratum](bonds/results/replication_paths.jsonl) · [Run this solution](REPRODUCE.md)

<!-- page -->

## Does it improve a shortest-path solver?

We inserted the learned ordering into classical IDA*. Every version used the same admissible one-piece bounds, all **276 paired pattern databases** for the 24 two-sticker pieces, permutation parity, and the exact three-turn finish. The model affected only which legal branch was explored first. All methods returned independently certified shortest sequences on **1,024 fresh 4D starts**. The goal was to reduce the work needed to find and certify a solution. [Search implementation, full words and independent verification](optimal/README.md)

The validation-selected classical rule expanded **25.76 states** per puzzle and took **2.280 ms** on average. The compact 3D-trained model used **16.16 states and 1.618 ms**, and the compact 4D-trained model used **10.16 states and 1.209 ms**. The median expansion count remained four for the classical and compact 4D model: much of the mean improvement came from avoiding expensive wrong branches. Timing used one CPU thread and three interleaved runs per start.

**A stricter classical check.** We gave each of five hand rules the entire test set and compared with the best in hindsight. An edge-weighted rule reached **12.77 expansions and 1.356 ms**. In this repeat the 4D-trained compact model still improved both outcomes: **20.5% fewer expansions** (97.5% paired interval 8.4–31.9%) and **12.3% less elapsed time** (3.8–20.8%). The interval reselects the best hand rule within each bootstrap sample. The 3D-only guide lost this stricter optimal-search comparison. [All five classical orderings](optimal/results/hand_audit_summary.json)

### Two other viable project topics

**Learned lookahead on a search graph.** Pretrain a GNN on 3D shortest-move labels, then fit it on 192 labeled 4D states with 96 validation states. On 384 fresh 4D positions, it ranked a shortest first move highest **87.2%** of the time, versus **79.9%** for classical two-ply pattern search. With the same lookahead and finishing table it solved **99/128** exact-distance-six puzzles against **79/128**. A dedicated three-plus-three meet-in-the-middle solver solves all puzzles within six turns. This is a project about better decisions under fixed lookahead. [Lookahead experiments](ranking/README.md)

**Predict pattern-database weights once per puzzle.** A 3D-trained cubie GNN assigned search weights from a 4D scrambled state. It solved **284/384** versus **207** for standard summed piece distances and **264** for 276 coupled pair tables. On those very same starts, a classical frame-coherence rule solved **357**. This makes the cached model an informative pattern-database comparison, while the contact model offers the stronger overall project. [Cached weights and the classical stress test](pdb/README.md)
