# Can a GNN learn to look ahead on a four-dimensional cube?

A classical pattern database knows how far each individual cubie is from its home, including the orientation of its stickers. Minimizing the sum of these distances can still recommend the wrong turn because fixing several cubies together is a different problem. We gave a neural network the same two-ply search tree as a classical heuristic. Its nodes are reachable cube states. Learned messages from the 47 legal non-reversing second moves tell each candidate first move which continuations look promising.

**Primary transfer result.** A network pretrained on the ordinary 3D cube, then fitted on 192 exact 4D examples and selected with 96 separate 4D validation examples, ranked a shortest-path action first on **87.24% of 384 new 4D puzzles**. The strongest validation-selected classical two-ply rule reached **79.95%**. The paired difference was **+7.29 percentage points** (95% interval +3.65 to +10.81). The same graph network initialized from scratch with the same target-label budget reached **80.34%**. Pretraining added **6.90 points** (+4.04 to +9.90). The confirmation set was specified before few-shot fitting. Two target samples/seeds share a source checkpoint. Intervals resample puzzles within exact distance after averaging the seeds. [Follow-up protocol](fewshot_protocol.md) · [Paired results](results/summary.json)

![Graph-guided move rankings and full-cube solves on the independent 4D set](results/transfer.png)

Each of the three exact distances contributes 128 fresh all-axis puzzles. At distance six, either pretrained fit solved **99/128** entire puzzles, compared with **79/128** for the classical method (+15.63 points, 95% interval +7.81 to +23.83). The GNNs returned 96 and 98 shortest paths respectively. The classical policy returned 77. All methods used the same width-one search, eight-move cap and three-turn goal lookup probed on the complete two-ply frontier. That lookup already solved every depth-four and depth-five state by itself. The fresh 384-case run took 2.01–2.02 seconds per GNN fit and 1.53 seconds for the classical width-one rule, using the same CPU implementations and batching. [Every scramble and complete return word](results/fewshot_paths.jsonl)

| Fresh depth-six example | Turns, in execution order |
|---|---|
| Scramble from solved | `ABC bAC BCd CAd CBD BAd` |
| Complete solution from either GNN | `BAD CBd CAD BCD bAc ABc` |

The fixed coordinate axes are A, B, C and D. Uppercase denotes the positive direction and lowercase the negative. The first letter specifies an outer layer and the next two give the rotation direction in its plane. Both networks received only the scrambled state and found a complete solution. The classical width-one rule exhausted its budget on this example. The first action is one of two certified shortest choices.

## Graph and training data

A receiver at depth one represents one of 48 candidate moves. Each candidate has 47 permitted depth-two continuation states. A shared MLP embeds each state’s pattern statistics. Three learned attention channels combine the messages from the candidate’s continuations, then an MLP scores the context and candidate together. The 3D graph has the same form with 12 first moves and 11 continuations apiece. The expanded representation unfolds the local state graph as a tree, so a transposition can appear more than once. [Graph implementation](scores.py) · [Cubie patterns and features](features.py)

The dimension-independent model uses five global statistics and five statistics for each of three shared piece classes (one sticker, two stickers, and three or more). The populations of cubies and stickers normalize each class. Messages include the maximum cubie distance, the sum and squared sum of distances, and counts of wrong stickers and misplaced or misoriented cubies. Both classical and learned methods have the same perfect one-cubie tables built on the target move definition. Simulator transitions, cubie identities, the legal generators and known puzzle geometry are provided. The network learns how to combine this information across continuations.

Source pretraining uses 3,072 3D states and 768 independent source validation states at true distances four, five and six. Each target fit uses 48 or 192 target training examples across these same distances. The feature normalization, head and message parameters adapt on that target subset. Each fit selects its epoch by cross entropy on 96 target validation labels. The two target head-to-head comparisons match target training data, validation cases, optimizer and schedule. With 48 training states, the pretrained model reached 81.12% on the fresh target test. Its 1.17-point difference from classical search was inconclusive (−2.73 to +5.08). Direct zero-shot deployment using absolute population-normalized features reached only 10.42% on the original 4D test; exploratory relative-cost normalization raised this to 59.51%, below the classical comparator. Target experience matters. [Source and ordinary learned baseline](transfer.py) · [Few-shot adaptation](fewshot.py) · [Relative-cost control](relative_protocol.md)

## Optimal labels and comparable classical rules

The oracle exhaustively generates all move permutations through radius three. It records the bitmask of all shortest possible first turns for each permutation. Matching a prefix from the query state to the complete precomputed goal ball resolves distances through six and **every** shortest first move. A 32-sticker hash only prefilters possible matches. Successful matches are checked on all 216 colors, and duplicate hash buckets retain all distinct entries. The 4D goal ball contains 72,665 colored states. Directed prefix lengths one, two and three contain 48, 1,864 and 70,752 distinct shortest permutations. A valid full path of length four to six crosses the goal three-ball within the first three steps; any shortest path has a shortest prefix. The implementation cross-checked all labeled actions for 96 earlier oracle states from exact distances one through four. [Oracle](oracle.cpp) · [Sampling and audit](dataset.py)

The initial 4D dataset contains 1,152 exact training states, 384 validation states, and 768 disjoint test states at the same three distances. Endpoints are from independent canonical scrambles, rejected if their true distance differs from their generating length or any coordinate axis lacks a displaced sticker witness. The test reports fractional credit under uniform ties. The main fresh set contains another 384 disjoint targets. Labels require target search during training and evaluation. For these small certified depths, the exact algorithm is a realistic solver in its own right.

Classical comparators include maximum, sum and squared sum of oriented one-cubie distances, misplaced cubies, misplaced stickers, and lexicographic combinations, with one or two plies and first-level tie breaks. The selected classical score minimizes a second-step squared distance sum and breaks ties with the first-step sum. All candidate selection uses the original validation set. The matched learned classical baseline fits linear leaf and parent costs and uses a deterministic classical best-child backup. It receives the same 1,152 exact 4D training states as the full-size 4D neural model.

| Original 768 test puzzles, exact shortest first move | Accuracy |
|---|---:|
| Selected classical two-ply pattern heuristic | 79.30% |
| Fitted linear two-ply lookahead | 85.22% |
| One-ply MLP | 75.85% |
| Two-ply attention GNN fitted on 1,152 4D examples | 92.97% |
| 3D-pretrained GNN fitted on 192 4D examples | 87.21% |

The full-size GNN gained 13.67 points over the selected classical rule (10.68 to 16.67) and 7.75 points over the fitted linear lookahead (5.34 to 10.16). Reassigning complete bags of second moves to the wrong first moves with the fitted weights held fixed reduced neural accuracy to 2.04%. This severe inference intervention checks dependence on the correct parent–child incidence. On the 735 cases where the classical leading score was unique, the GNN had 93.20% accuracy versus 80.00% for the classical scorer. The gain extends beyond ties. Adding the exact three-ball lookup to both two-ply rankings increased accuracy to 95.31% for the full-size GNN and 89.71% for classical search. [All classical variants](results/ranking.json) · [Controls and confidence intervals](results/controls.json)

## Where classical search wins

The full-size 4D-trained GNN also played full scrambles. A fairer practical comparison increases classical beam width. Over 1,056 cases, the width-one GNN took 17.18 seconds versus 16.70 for a width-two classical beam with the same perimeter. Across 96 fresh seven-turn scrambles, the GNN solved **69** versus **56** (+13.54 points, interval +2.08 to +25.00). With nine-turn scrambles it solved **8** versus **17**, and with eleven-turn scrambles **2** versus **2**. Those fresh generating lengths are upper bounds on distance. These comparisons measure the local machines’ implementations and alone do not establish a general speed advantage. [Per-case paths for the GNN](results/full_paths_frontier.jsonl) · [Classical methods and exact words](results/classical_paths.jsonl)

A direct exact meet-in-the-middle solver, using three steps on either side, solved **all 768** original test cases at depths four through six. It took 4.87 seconds over all 1,056 inputs after compilation and setup, and solved only two of the seven-turn starts within that six-turn horizon. A sufficiently large exact table can dominate the learned policy in a tractable shallow regime. At the same fixed two-ply graph budget the learned scorer makes better decisions. Across the released full-path files, 6,880 successful solver outputs independently replayed to solved. This counts repetitions across fits and search conditions, and is distinct from the number of unique puzzles.

## Reproduce

From this folder within the arbCube repository, use Python with CPU PyTorch, NumPy, Matplotlib and a C++17 compiler. The default repository path assumes this folder is under `experiments/<study>/ranking`. An alternate checkout can be passed with `--repo /path/to/arbCube`. The sibling `pdb/cubie_table.py` provides the shared oriented-cubie tables. Large feature arrays and the compiled oracle are temporary.

```sh
python dataset.py
python scores.py
python transfer.py
python relative.py
python controls.py
python fewshot.py
python rollout.py
python rollout.py --probe
python classical_extra.py
python fewshot_paths.py
python summarize.py
python figure.py
```

No target solution or generating scramble reaches the policy. For blind solving checks, the evaluation harness reconstructs the starting colors from each saved scramble and independently replays every returned word with the forward-permutation implementation. Unsuccessful trials retain null solution fields.
