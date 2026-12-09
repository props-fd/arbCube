# Choosing complete solutions in a common reference frame

The published planner predicts turns in the cuber’s current grip. Its independent style evaluator scores physical face turns with the original scramble held fixed. This experiment asks whether training a piece graph in that same frame changes the full solutions it selects.

## Fixed-frame training

Use the released solver and machine-learning dependencies. From the project directory run these commands. The intermediate tensors can be regenerated from the archived human reconstructions.

```sh
python plan_ranking/prepare.py --out /tmp/arbcube_canonical.npz
python plan_ranking/fixed_graph.py --data /tmp/arbcube_canonical.npz --device mps
python plan_ranking/fixed_tree.py fit --data /tmp/arbcube_canonical.npz
python plan_ranking/evaluate.py actions --data /tmp/arbcube_canonical.npz
python plan_ranking/evaluate.py plans
python plan_ranking/evaluate.py solve --scramble "L2 D' B' U' R' F2 B' R D2 F U2 F2 R2 D L2 D' B"
```

The GPU experiment uses PyTorch’s Apple Metal backend. Use `--device cpu` to reproduce on another platform. Both physical and degree-preserving rewired graphs have identical parameter counts, sample order, nine passes through the training data, move priors, and validation checkpoint rule. The trainable graph parameters, gradients and optimizer moments are recorded in `results/training.json`. The piece-feature Extreme Gradient Boosting model uses the same states, previous two moves, training labels, and prior, with up to 200 boosting rounds and validation stopping. A fourth comparator uses the previously released four-turn frequency table. That table was fitted to the larger original human training fold, including solves whose starting scrambles contain rotations.

We map each observed action into the original scramble frame, remove grip rotations, combine consecutive turns of the same physical face, and replay the full path to verify the solution. Separate people supply training, validation and test examples. The inputs at each decision consist of a pre-move board and previous actions in the resulting canonical sequence. This representation targets the *reduced physical solution*. Adjacent turns can cancel during canonicalization, so agreement with these labels describes reconstructed solutions and is unsuitable as an estimate of live online next-token performance.

Every complete-plan scorer receives the same twelve legal plans for each of 240 official scrambles. Six cross colors each contribute a candidate from a shortest-move generator and one from a move-frequency generator. The scorer minimizes its average surprise on the canonical actions plus 0.005 times the emitted number of turns. The full plans are verified in both notation frames. The style score uses the separately trained frozen evaluator. Equal-weight paired intervals over scrambles accompany the means. The generator shares a frequency model with one classical scorer, which is relevant when interpreting its style scores.

## Held-grip guidance

The script below also puts the GPU-trained five-board model and its comparators inside the original stage beam. All use the same width and legal stage rules. Each selected path is rescored as one continuous trajectory and independently replayed, including the displayed instructions. One command prints all moves for a new scramble.

```sh
for model in track permuted_track history_tree hybrid_tree memory pca_memory
do
  python plan_ranking/guided.py "$model"
done
python plan_ranking/guided.py compare
python plan_ranking/guided.py track --scramble "R U2 F2"
```

The memory arms search for the nearest human training decisions from either learned piece embeddings or raw features. Use `python plan_ranking/cold.py` to measure predictions with a fresh index and interpreter. The five-board graph and tree models rebuild the four previous states using only actions that have already occurred. The comparisons use the existing retrospective benchmark. Reported uncertainty conditions on these fits.

