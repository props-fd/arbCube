# Which signals transfer from a 3D cube to a 4D cube?

A piece-slot GNN trained on the ordinary 3×3×3 cube picked a shortest-path action on **87.16%** of a depth-balanced suite of 3×3×3×3 states. A hand-coded score using two geometric changes reached **80.59%**. The paired improvement was 6.57 percentage points (stratified state bootstrap 95% interval 4.54–8.47). At exact distance four the corresponding rates were 64.26% and 59.38%. These are one-move decisions with known optimal choices.

## Results

Both metrics average equally over exact distances one through four. Top three is the probability of including at least one optimal action among three choices. Ties within 1e-6 of the cutoff receive their expected score under a uniform tie break.

| Policy | 3D top one | 4D top one | 4D top three |
|---|---:|---:|---:|
| Uniform legal move | 9.39% | 2.44% | 7.26% |
| Most solved cubies after the move, then most correct stickers | 72.39% | 66.21% | 91.76% |
| Geometric move-delta score | 77.78% | 80.59% | **96.95%** |
| Random weights in the same architecture, mean of three seeds | 51.84% | 64.66% | 79.83% |
| Trained 3D checkpoint | **100.00%** | **87.16%** | 95.70% |
| Rewire graph relations | 73.47% | 53.50% | 65.76% |
| Set explicit move deltas to zero | 58.81% | 14.31% | 37.50% |
| Apply both interventions | 7.68% | 0.55% | 1.50% |

The learned policy improved the first choice on the 4D suite. The geometric score more often retained an optimal alternative among three choices. Random initialization alone was influential in this architecture, with 4D top-one scores of 42.77%, 75.20% and 76.03%. Both learned graph computations and explicit geometry affected the trained policy at inference time. Rewiring and zeroing make some inputs physically unrealistic. They measure sensitivity of this checkpoint and supply no evidence about the achievable accuracy of models retrained without those signals.

## Exact labels and sampling

The fixed-frame quarter-turn generators come from the project's dimension-generic simulator. The 3D action set has 12 moves and 4D has 48. A complete reverse BFS through depth three gave shells of 1/12/114/1,068 states in 3D and 1/48/1,864/70,752 in 4D. Each move is scored as optimal whenever its child lies exactly one shell closer to solved. Multiple optimal moves receive equal credit.

The suite draws distinct states uniformly in each shell using separate puzzle seeds. For depth four, sample a uniform shell-three parent and a uniform legal move, reject inner-shell states, then accept a new state with probability 1/k, where k counts its edges back to shell three. This corrects the higher proposal rate for states with multiple shortest incoming edges. The 3D shell counts tested were 12/114/512/512; 4D used 48/256/512/512. The 3D checkpoint was trained on random walks, so source-suite states can overlap its earlier training data. The archived source checkpoint has seen one million 3D training states. Every 4D prediction here uses these frozen 3D weights without target training.

The audit uses the simulator's forward destination permutations and an independent depth-two meet-in-the-middle table. It verified all 13,968 action labels on 444 sampled states and checked uniqueness of every retained start.

## Interventions and controls

The model receives a graph of visible cubie slots with physical adjacency and dynamic edges connecting each piece to its home. It also receives two normalized candidate-move deltas for each affected cubie. The geometric baseline averages the gain in correct-facet sticker fraction minus the change in Manhattan distance to home, using the archive's existing normalization. The solved-cubie control simulates each move and counts pieces with every sticker on its home facet.

For rewiring, conjugate the static adjacency by a slot permutation that preserves piece type, fixedness and static degree. Independently reassign the sources of the dynamic home edges within the same strata, preserving the multiset of destinations and recomputing reverse messages. Retain node features, legal moves, geometric deltas and weights. Three fixed rewiring seeds leave 14–22% of original static edges in 4D. For the move-delta intervention, replace both candidate deltas by zero while preserving all graph features, move descriptors and weights. Aggregate the rewiring and random controls as mean scores across replicates for each state. Confidence intervals condition on this single trained checkpoint and the intervention seeds.

## Reproduction

Use Python, NumPy and CPU PyTorch. The retained run used Python 3.10, NumPy 2.2.6 and PyTorch 2.12.0. Set the archive path to the repository's existing cubetransfer.zip. Each command reads its original engine and model code directly from that archive.

```sh
python run.py --archive /path/to/arbCube/cubetransfer.zip
python audit.py --archive /path/to/arbCube/cubetransfer.zip
```

[geometry.json](results/geometry.json) records hashes of the exact source files and checkpoint, sample seeds, shell counts, individual replicate scores, paired intervals and per-depth results. [333.npz](results/333.npz) and [3333.npz](results/3333.npz) retain sticker states, exact depths, all optimal-action masks, and per-state top-one/top-three scores for every policy and replicate. [audit.json](results/audit.json) records the independent label checks and dataset hashes.
