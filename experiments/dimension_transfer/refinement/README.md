# Can a 3D-trained policy shorten a complete 4D or 5D solution?

A constructive solver produced complete solutions from the scrambled sticker state on all 32 four- and five-dimensional test puzzles. We asked whether a move scorer trained on the ordinary 3D cube could shorten a piece of one of those solutions while preserving its effect everywhere in the cube.

**A complete example.** One 5D puzzle started from an 80-turn scramble. The constructive solver returned 9,718 quarter turns. Collapsing adjacent powers of the same generator reduced that to 9,428. GNN-guided search cut four more turns from ten sampled windows. The resulting 9,424-turn solution replays from the scrambled sticker state to solved. The download lists all 80 scramble turns, the starting color state and every solution turn in order. [Complete 5D sequence](results/example_5d.txt)

## Selecting and certifying edits

First we collapsed adjacent powers of a quarter turn modulo four. This removed 5,664 turns from 188,838 across the 32 complete solutions (3.0%). Then we drew ten disjoint eight-turn windows from each simplified path with a fixed seed and offsets independent of the contents. Each method had the same 320 windows to inspect. Together they span 2,560 of the 183,174 simplified turns.

For each window, applying its inverse to a solved cube gives a relative state. A short path from that state back to solved is a candidate replacement. The GNN and control policies see only the relative state. Search uses a four-state beam, a seven-quarter-turn cap, the native legal moves and an optional two-turn exact suffix. We retain the shortest verified proposal from each policy, including its unaided beam, aided beam and direct table lookup. An exhaustive lookup of effects achievable in at most two turns is also evaluated independently.

To accept a candidate, we placed a distinct integer label on every sticker, applied the original eight turns and compared all labels against the candidate’s result. This certifies equality of the two permutations in every surrounding solution context. After reinserting the selected windows, we checked the full permutation and replayed the entire assembled word on the test scramble. The reference code uses the same 3D-trained GNN and nine-feature linear control as the patch-transfer experiment. [Selection and controls](protocol.md)

## Measured reduction in full-path length

| Refinement after adjacent simplification | Additional turns saved, 32 paths | Windows shortened / 320 | Complete paths shortened / 32 |
|---|---:|---:|---:|
| Exact lookup within two turns | 0 | 0 | 0 |
| Successor sticker agreement | 36 | 12 | 11 |
| Frozen 3D active-axis patch GNN | 46 | 18 | 14 |
| 3D-trained linear scorer on the same features | 46 | 17 | 14 |

The GNN saved an average of 1.44 turns per parent solution. Relative to sticker agreement, the paired mean difference was +0.31 turns, with a 95% parent-bootstrap interval of −0.06 to +0.69. Relative to the linear scorer, the difference was zero (−0.31 to +0.25). The GNN and linear model also achieved their respective 46-turn reductions without a lookup finish. The symbolic simplification step dominated the overall reduction at the tested budget. These results demonstrate transferable local edits with no measured aggregate improvement over the linear scorer. [Results by dimension, scramble length and method](results/summary.json)

For example, the GNN replaced the eight-turn segment `bAC bCD bCD bAc bCd bAd DAB DAB` by `bAC bCD DAB DAB`. That four-turn replacement has exactly the same effect on all 216 labeled stickers of its 4D parent. Both controls found a different, equally short valid replacement. In the compact notation, the first letter selects an axis and layer side, and the final two letters specify the rotation plane and sign. Upper- and lowercase letters denote the positive and negative directions respectively.

All original, simplified and postprocessed words are retained. The archive contains each complete path, its sampled offsets, exact candidate effects, every proposed subsequence and the accepted choice for each method. [Full before-and-after transcripts for every puzzle](results/paths.jsonl.gz)

## Reproduce

Run from this folder with the constructive results and the 3D patch model checkpoints in their sibling experiment directories. Python, NumPy and CPU PyTorch suffice for replay or rerunning the refinement experiment.

```sh
python refine.py --archive /path/to/arbCube/cubetransfer.zip
python summarize.py
python replay.py --archive /path/to/arbCube/cubetransfer.zip
```

The runner checks the simulator archive and records SHA-256 digests for the parent transcripts and learned weights. The replay command checks the retained transcripts without running the policies. [Inputs and settings](results/metadata.json)
