# Retrieving previous human decisions in a learned cube representation

Can a graph network recognize a new situation that calls for a move it observed in a different training solve? At a held-out decision we look only at the current cube, its two preceding actions and the frozen next-action predictor's usual history. The memory contains all 283,146 human training decisions. Labels, athletes and starts from validation or test are never inserted into the retrieval index.

For the graph key we take the 160-dimensional output of the last hidden layer of the frozen, seed-737 Corner–Edge Pair Graph Neural Network. This output combines location-aware piece embeddings, learned messages along 24 prospective corner–edge pairs, center colors and the preceding moves. For the classical control we one-hot encode the 54 center-relative sticker colors, six observed centers and two previous moves, center them on the training fold and use principal component analysis fitted on that fold to obtain 160 dimensions. Both embeddings are then scaled to unit length. PCA preserves high-variance sticker information and is free to use exactly the same candidate training rows as the learned graph key.

We group the training keys by immediately preceding action (including the start marker). Each query computes an exact dot product against every eligible key in its bucket, using PyTorch matrix multiplication and nearest-neighbor selection. The action distribution is a temperature-weighted vote with 0.1 training-class-frequency pseudocounts. Distance ties are resolved by PyTorch top-k. The validation actions select the neighbor count from 4, 16 or 64, the temperature from 0.015, 0.05 or 0.15, and the mixture with the same ten-action graph from 0 to 1 in steps of 0.02. A mixture of zero retains the graph without retrieval. Reported stand-alone memory scores use the neighborhood chosen for the final mixture.

### Reproduce

Run from the human-style planner project root with its Python requirements installed. The experiment uses the local Apple GPU to encode graph vectors and query both indexes. It logs the actual device holding the index, training counts by bucket, and elapsed search time. All pre-existing network weights are frozen. Index construction and query time on the original machine can vary with concurrent work. The deployment class builds an index from the included training data at initialization, so the project can ship without a redundant copy of the embedding matrix.

```sh
python graph_memory/evaluate_memory.py --root . --output graph_memory/results
```

```python
from memory_policy import MemoryPolicy

policy = MemoryPolicy(project_directory, settings_directory, arm="graph", device="cpu")
log_probabilities = policy.predict(held_frame_boards, previous_actions)
policy.close()
```

Use the classical arm to substitute the PCA features with the same search protocol. Each score represents a recording-level next action on the 27-way held-view vocabulary. Test uncertainty resamples the 65 test athletes with replacement, retaining their complete histories. The rotation-novel literal-turn slice omits every test board that appeared in training even after center color normalization and any of 24 proper rotations.

## Results on people outside the training set

| Method | 108,566 observed next actions | 66,671 direct face turns on unfamiliar cube positions |
|---|---:|---:|
| Graph predictor with no retrieval | 75.29% | 74.47% |
| Previous candidate-effect graph predictor | 75.32% | 74.50% |
| Neighbors in classical principal-component space alone | 64.66% | 61.13% |
| Neighbors in learned physical graph space alone | 72.69% | 71.02% |
| Graph predictor with classical retrieval | 75.35% | 74.51% |
| Graph predictor with learned physical retrieval | **76.01%** | **75.07%** |

Retrieval from the learned graph gained 0.68 percentage points over the previous candidate-effect graph (paired 95% interval 0.59–0.89) and 0.66 points over the same predictor with classical retrieval (0.56–0.89). On unfamiliar cube positions restricted to ten preceding literal actions, 41,298 direct turns remained. Learned retrieval reached 80.48% and classical retrieval reached 79.81%, a paired gain of 0.67 points (0.49–1.06). The increase over the original graph was largest during last-layer actions, 84.79% versus 83.44%. Test move log loss decreased from 0.8239 for the original graph to 0.7991 with graph retrieval.

Five-board boosted trees augmented with ten-action frequency counts reached 71.99% overall and 70.29% on direct turns on unfamiliar boards. The graph with retrieval gained 4.02 points (3.62–4.24) and 4.79 points (4.26–5.35), respectively. This paired check requires exact agreement on all three join keys: held-out action row, athlete identity and rotation-novel/direct indicator. Run `paired_history_tree.py --memory results/decision_audit.npz --trees PATH_TO_TREE_DECISION_AUDIT --out results/paired_history_tree.json` to compare any reproduced copies of these evaluations.

### Do the physical links matter for retrieval?

The edge control uses the corresponding seed-737 graph trained with all 24 corner–edge pair edges rewired, keeping endpoint degrees, data and architecture matched. We use that network only to encode keys. Both retrieval mixtures keep the identical physical ten-action predictor as their base and select the neighborhood and mixture on validation. The control selected 64 neighbors, temperature 0.015 and 22% retrieval weight; physical graph keys selected 26%.

On their own, neighbors found using physical links predicted 72.69% of actions correctly versus 72.20% with rewired links (gain 0.49 points, 95% interval 0.35–0.74). On unfamiliar positions restricted to directly reported turns, the scores were 71.02% and 70.60% (gain 0.42 points, interval 0.25–0.75). The two final mixtures with the strong physical base scored 76.01% and 76.02% overall (physical minus rewired −0.01 points, interval −0.09 to +0.14). The gain from using learned keys over a classical distance is larger than the gain from using physical edges, and the final hybrids were indistinguishable at this sample size.

To reproduce the reported paired comparison against five-board trees using the distributed per-decision audit files, run this command from the project directory.

```sh
python graph_memory/paired_history_tree.py --memory graph_memory/results/decision_audit.npz --trees history_tree/results/decision_audit.npz --out graph_memory/results/paired_history_tree.json
```
