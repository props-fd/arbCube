# Piece-level supervised graph policy

A human cross uses four edge pieces, and each first-two-layer insertion joins one corner and one edge. The piece model recovers the 12 edges and eight corners from 54 stickers. Each node observes its oriented sticker colors relative to the six current centers, its location, and sticker agreement with the solved colors at that location. These are deterministic functions of the state and carry no next-move, stage, future-turn, or player information.

The graph has 24 possible pair slots, one for each combination of cross face and corner on that face. Each slot receives one message from the corner and one from its adjacent middle-layer edge. It sees whether their two touching side colors match and whether either piece is solved. A shared learned function combines the messages. Pair representations send a mean message back to their incident pieces. The readout keeps the oriented locations of the pieces and pair slots, the center colors, and the two preceding actions. It predicts the next move, current stage, and remaining actions. The move head adds a move-frequency prior fitted exclusively to the human training fold.

## Controls and data

The degree-preserving control relabels all edge endpoints. It retains every piece's degree, 24 pair slots, the individual piece features, labeled-input budget, hidden widths, loss, readout, and parameter count. No original corner–edge link survives this permutation. The side agreement and pair messages now refer to the rewired partners. The comparison tests the joint contribution of the physical pairing and its derived pair features. Both models have explicit piece identities. Comparing the piece graph with the previous sticker graph also changes encoding, readout, parameter count and optimization.

The original tree baseline uses 92 features. A separate 328-feature gradient-boosted tree control also receives the same located piece colors, oriented codes, solved-sticker flags and side-agreement values as the physical graph. It retains the 92 original variables, including their hand-engineered summaries. It fits 200 rounds or stops earlier by validation loss and trains all three heads. Inference uses the same previous-move prior and requires only the observed state and two previous actions. The numerical piece IDs are also represented explicitly through individual color columns.

All fits use the same 283,146 actions from 4,505 human training solves. Both neural arms start at seed 737 and use 1,658,880 training presentations. Each of the 15 validation checks uses the same 8,192 validation actions as the sticker comparison. The selected checkpoint minimizes validation move log loss. The continuation restarts the optimizer at a reduced learning rate, mixes the same training fold again, and visits 25 additional blocks of 110,592 presentations, for 4,423,680 cumulative presentations. Validation may retain the starting model. The test fold is the same fixed one used in the earlier report. Follow-up tuning after reviewing that earlier report makes these extension results retrospective on this benchmark.

## Reproduce

From the project root use Python with the released experiment requirements. The pretrained base checkpoints are included, so continuation can be run on its own.

```sh
python model/train_cubie.py
python model/train_cubie.py --rewired
python model/train_cubie.py --start-from model/checkpoints/cubie_graph.pt --name cubie_graph_extended --lr .00065 --epochs 25 --previous-presentations 1658880
python model/train_cubie.py --rewired --start-from model/checkpoints/cubie_rewired.pt --name cubie_rewired_extended --lr .00065 --epochs 25 --previous-presentations 1658880
python model/train_cubie.py --seed 738
python model/train_cubie.py --rewired --seed 738
python model/ensemble_cubie.py
python model/train_cubie_tree.py
python model/cubie_audit.py --new-trees
python model/cubie_audit.py --new-trees --extended --ensemble
```

For the planner, load any neural checkpoint with `open_history_policy(path)` and use `predict_history(states, context, model)`. For the piece-feature tree, `with load_boosted_policy(family="cubie") as model:` loads the three fitted heads in an isolated worker and `model.predict(states, context)` returns move logits, stage logits, and estimated remaining moves. Both APIs accept an array of N by 54 sticker colors and N by 2 previous moves. Use 27 for a missing move.

A second independently initialized pair uses seed 738 and the original 15-block schedule. The ensemble mixes the two members’ predicted move and stage probabilities and their remaining-distance estimates. It selects a probability weight on the validation fold, in 0.05 increments. Its first member is either the seed-737 base or continued-run checkpoint, selected solely by validation move log loss.

The JSON files record the validation learning curves, test subsets, model sizes, number of presentations, and elapsed training time. The independent model audit checks all 24 solved grips, reconstructs 512 physical boards from the encoded pieces and centers, verifies all 24 directed corner-to-pair links disappear under rewiring, and resamples 65 test athletes to estimate paired 95% percentile intervals. The novelty analysis includes exact state matches in the recorded view and a stricter separate slice that excludes all states appearing in training after center normalization and any of the 24 proper cube rotations. The training corpus is fixed and stored in the adjacent data directory.

## Measured neural performance

| Model | Training presentations per seed | Top 1 | Top 3 | Stage | Remaining MAE | Move log loss |
|---|---:|---:|---:|---:|---:|---:|
| Feature-matched boosted trees | 283,146 distinct actions | 71.79% | 89.02% | 89.71% | 6.01 | 0.931 |
| Original long sticker graph | 1,658,880 | 56.45% | 83.25% | 85.30% | 6.71 | 1.321 |
| Piece graph, seed 737 | 1,658,880 | 74.21% | 89.57% | 91.68% | 6.13 | 0.878 |
| Rewired pieces, seed 737 | 1,658,880 | 73.79% | 89.35% | 90.75% | 6.43 | 0.892 |
| Piece graph, seed 738 | 1,658,880 | 74.36% | 89.64% | 91.68% | 6.13 | 0.872 |
| Rewired pieces, seed 738 | 1,658,880 | 73.91% | 89.45% | 90.85% | 6.44 | 0.890 |
| Two-seed piece graph | 1,658,880 each | 75.14% | 90.09% | 92.09% | 6.00 | 0.838 |
| Two-seed rewired pieces | 1,658,880 each | 74.78% | 89.87% | 91.30% | 6.27 | 0.853 |

There are 350,347 fitted parameters per piece model, versus 51,515 in the original sticker graph. The training presentation count is matched, while model capacity, representation and optimizer differ. Physical and rewired arms match exactly in these respects. Each tested seed favored the physical graph on the overall next-move and stage tasks. Extra optimizer updates on seed 737 raised its maximum validation accuracy from 75.99% to 76.49%; validation move log loss got worse, so both continued arms selected the original weights. Splitting compute across two independent fits improved the frozen likelihood and accuracy. These comparisons count one training seed per independent fit; the athlete intervals in the audit do not quantify training-seed uncertainty.

On the 78,776 held-out positions that remained unseen even after comparing all 24 proper rotations of center-normalized training states, the seed-737 physical and rewired models had 69.52% and 69.27% next-action accuracy. The original sticker graph scored 51.53% and the original boosted tree 55.97% on those same positions.

The 328-feature classical control rose to 71.79% next-move accuracy. The single physical graph led this control by 2.42 percentage points (paired 95% athlete interval 1.84–2.67). The two-seed graph led by 3.35 points (2.82–3.57), with a 2.38-point stage gain (1.59–3.60). Their remaining-work errors were comparable. On rotation-class-novel states, the ensemble achieved 70.67% against 66.57% for the feature-matched trees. These are differences in prediction on identical human moves. The solver experiment measures whether they transfer to full plans.
