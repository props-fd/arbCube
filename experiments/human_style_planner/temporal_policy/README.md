# Predicting the next human action with ten past moves

This experiment predicts the next of 27 recorded actions from the current cube state and up to ten earlier actions in the same recording. The 27 classes are the 18 face turns and nine whole-cube viewing rotations. During prediction the model receives the observed history up to the current action. Measuring agreement at each recorded step is a separate task from generating an entire solution from a scramble.

## Reproduce

Use the experiment's Python environment with PyTorch, NumPy, and XGBoost. From this directory, set PROJECT to the human_style_planner directory containing the prepared data and checkpoints. Run the following commands.

```sh
python run.py --root "$PROJECT" --output results
python slices.py --root "$PROJECT" --weights-dir results --output results/slices.json
```

The tree model runs in the project’s isolated XGBoost worker. If the dependency is installed in a separate package directory, set TWISTY_XGBOOST_PATH to that directory. Numeric calibration can vary slightly between PyTorch or BLAS versions.

## Method

The original piece graph updates a corner and edge through each of 24 possible first-two-layer pair slots. Its move and stage distributions come from the published two-seed ensemble, whose weights stay fixed. The new part learns human algorithm continuations from the preceding ten moves. It has two components.

- A classical variable-order move model counts suffixes of one to ten actions on the training recordings. Each level backs off to the next shorter context. Four smoothing strengths compete on a fixed development sample.
- A temporal neural network embeds each observed action and predicts a distribution over next moves. A second head gives a separate distribution for each of the seven human-solve stages. During training, stage annotations supervise that head. At inference, the graph estimates the stage from the current state, and the temporal head averages its distributions using those stage probabilities. The preceding move positions are retained and all start-of-solve histories are left-padded with a special symbol.

The fused score combines the graph log probability, the change from a two-move to a ten-move count model, the change from the two-move count model to the unconditional temporal network, and the change from the unconditional temporal network to the predicted-stage mixture. Four scalar coefficients minimize development next-action cross entropy. The matched rewired and tree arms each fit their own four coefficients by the identical rule, using the same learned temporal network and counts. The classical tree-plus-counts arm receives the two count-model terms and the tree's state prediction, using two learned coefficients and zero coefficients for the neural temporal terms. The stage and remaining-work outputs from the graph are unchanged. The new experiment evaluates next-action predictions only.

## Comparisons and splits

The physical and rewired graph arms share the same node identities, widths and number of links. Rewiring changes both the incident neighbors and the pair agreement features computed on them. The feature-matched trees use the same oriented pieces as the graph. Additional arms isolate temporal signals by omitting the board, using the same history-conditioned network on top of the tree model, and using the unmodified physical or rewired graph.

The only examples used to train the temporal weights and count tables are the 283,146 training actions. The experiment uses 16,384 reproducibly sampled validation actions for smoothing, checkpoint selection, and fusion coefficients. It reuses the project's existing athlete-disjoint benchmark. Its scores are exploratory because that benchmark was already examined in earlier project rounds. The 8,000 paired bootstrap resamples draw whole test athletes and retain all their actions. Intervals quantify test-athlete sampling variability for this fit. They do not estimate variability across temporal model initializations.

## Inference

```python
from context_policy import ContextPolicy

policy = ContextPolicy(project_directory, "results", arm="physical")
log_prob = policy.predict(states, previous_moves)
policy.close()
```

Pass a batch of sticker observations with shape N by 54 and an equally sized batch of chronological move histories. Histories are truncated to the last ten actions or left-padded with 27. Every return row contains log probabilities for the 27 possible next actions.

Available arms are physical, rewired, original, original_rewired, tree_context, tree_counts, tree, ngram and temporal. The settings, temporal checkpoint, and count tables in results together reproduce the extension using the original frozen project checkpoints. Per-stage, first-action and later-action metrics and paired intervals are in metrics.json. slices.json records notation provenance and rotation-novel results when the additional audit has run.
