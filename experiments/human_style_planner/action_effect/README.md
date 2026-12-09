# Scoring the effect of each possible next move

This extension asks whether simulating candidate moves helps imitate humans who use the cross, first two layers, orientation, and permutation method. For each observed board, the policy tries all 18 face turns and all nine viewing rotations and obtains a hypothetical successor for each. The simulator applies the project’s exact sticker permutations. The human action label is used only as the training target.

The ranker computes seven measurements for each of six possible cross faces. It counts correctly placed stickers, matching neighboring sticker pairs, solved edge pieces on the face, solved corner pieces on the face, solved corner–edge pairs, pairs with both side stickers matching, and matching individual side stickers across those pairs. A shared neural network compares the change from the initial board for each possible move, along with the initial measurements, center colors, action identity, and four prior turns. All 27 candidates participate in each training cross entropy.

The neural ranker is trained on the existing 283,146 human training actions. The checkpoint minimizes cross entropy on the fixed 16,384-action validation sample. For each base policy separately, a two-coefficient log-linear calibration combines the frozen base log probability and the ranker’s score beyond the project’s two-action move-frequency prior. The unmodified base is an allowed validation choice. Validation also selects the strength of the original temporal extension. All data splits are unchanged.

Physical graph, rewired graph, and boosted-tree arms receive the *same* afterstate ranker. Every arm therefore gets the true hypothetical legal outcomes. Rewiring in this comparison affects the original graph branch only. The tree-plus-ranker and tree-plus-temporal-plus-ranker are hybrids that contain the shared neural ranker. The inherited comparison against classical boosted trees with longer move counts (without the ranker) is also reported. A marginal benefit from this experiment should be attributed to learned action-effect scoring over frozen predictions. This experiment does not refit the graph layers or search over full plans.

## Reproduce

Install the same Python environment and XGBoost worker dependencies as the ten-action history experiment. Set PROJECT to human_style_planner and CONTEXT to the directory containing its context_policy.py and run.py. The history experiment’s settings, temporal weights and count tables must be present in CONTEXT/results.

```sh
python train_after.py --root "$PROJECT" --context-directory "$CONTEXT" --context-results "$CONTEXT/results" --output results
python audit_after.py --root "$PROJECT" --context-directory "$CONTEXT" --context-results "$CONTEXT/results" --output results
```

The script places the large temporary cache of candidate effects in the operating system’s temporary directory and releases it at exit. It checks every candidate permutation against its inverse, compares an evenly sampled subset of stored continuous human transitions to the exact simulator, and verifies deployed physical-graph predictions against the scored benchmark. The state-conditional predictor supports the same held-view move histories as the context model.

```python
from afterstate import AfterstatePolicy

p = AfterstatePolicy(project, context_directory, context_results, "results", arm="physical")
log_probabilities = p.predict(states, previous_moves)
p.close()
```

Use physical, rewired, tree_counts, or tree_context as the arm. results/metrics.json includes a candidate-ranker-only arm as a reference, all base and fitted scores, athlete-bootstrap intervals on test actions, calibration coefficients, and validation history.
