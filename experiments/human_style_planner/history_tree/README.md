# Five-board boosted-tree comparison

This experiment tests whether the graph policy's causal motion history can also improve a classical predictor. Every method predicts the next of 27 actions, including viewing rotations. Inputs end at the observed board and use at most ten chronological preceding actions from the current solve.

Starting from the current sticker state, the code inverts its four most recent actions to reconstruct five observed boards. Padding repeats the earliest available board. The ten-action history explicitly represents missing moves with 27. Each frame describes all 20 movable pieces by their absolute sticker-color identity, current location and oriented colors. Six labeled face centers preserve the current grip. The five frames provide 430 position and color features. Adding the ten move tokens gives 440 tree inputs. The original 328-feature single-board boosted tree, trained on the same 283,146 actions, initializes the class logits. The history model adds up to 160 rounds of multiclass gradient boosting and includes early stopping against 16,384 fixed validation actions. Its round count is selected by validation log loss.

The **tree** arm uses the original tree and the additional tree correction. **tree_counts** adds the previously fitted classical variable-order frequency model for the ten preceding turns. **tree_context** uses the same learned temporal module as the graph comparison. This last arm includes a neural history component. Each arm uses a validation-only nonnegative multiplier for the tree correction, including the option of zero. Training accuracy is not reported because the frozen tree already saw the training trajectories. All evaluation uses the same complete athlete-disjoint test set as the graph. Per-athlete bootstrap intervals use 8,000 shared resamples. Previous published comparisons reused this cohort.

## Results

| Predictor | All 108,566 actions | 66,671 directly recorded face turns on rotation-novel boards |
|---|---:|---:|
| Five-board trees | 71.89% | 70.30% |
| Five-board trees with classical move counts | 71.99% | 70.29% |
| Five-board trees with the learned temporal module | 72.04% | 70.21% |
| Graph ensemble with the five-board graph correction | 75.29% | 74.46% |

Against the classical counts arm, the graph gained 3.30 percentage points overall (95% athlete-bootstrap interval 2.80–3.52) and 4.17 points on direct turns in novel positions (3.54–4.58). The comparable differences against trees with the learned temporal module were 3.24 (2.65–3.50) and 4.25 points (3.49–4.68). The graph ensemble with no new five-board correction was within 0.02 points of the corrected graph on both slices. The tree stopped at 40 rounds under the validation rule.

## Reproduce

From this folder run the following in the project Python environment. PROJECT is the path to `experiments/human_style_planner`. The first command imports XGBoost in its own Python process. The second imports PyTorch and spawns isolated XGBoost workers. If XGBoost is installed in a separate package directory, set PYTHONPATH only for the training command and TWISTY_XGBOOST_PATH only for the evaluation command.

```sh
python worker.py --root "$PROJECT" --output results
python evaluate.py --root "$PROJECT" --output results --export-decision-audit decision_audit.npz
```

The first step creates a temporary cache of validation and test margin predictions in `results/temporary_predictions.npz`. The distributed artifacts include the fitted tree, calibration weights, fit configuration and metric summaries. The training step regenerates the cache. The inference interface accepts arrays of boards shaped N×54, and chronological action IDs shaped N×H. H can be zero or longer than ten.

```python
from history_tree import HistoryTreePolicy

model = HistoryTreePolicy(project_path, "results", arm="tree_counts")
try:
    log_probabilities = model.predict(boards, prior_moves)
finally:
    model.close()
```

The feature audit checks past frames against the stored trajectory at all four lags for a sample of windows. The deployment audit checks the public prediction function against offline scoring. Neither replay nor calibration uses the next human action at inference.

To reproduce the paired graph comparison, supply the decision audit written by the graph evaluation and the classical audit produced above. The script checks identical row identifiers, athlete indices and rotation-novel masks before estimating paired differences.

```sh
python paired.py --graph "$GRAPH_AUDIT" --tree decision_audit.npz --output results/graph_comparison.json
```

