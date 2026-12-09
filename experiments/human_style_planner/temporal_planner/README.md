# Does seeing ten past moves help plan a complete solve?

The input is a scrambled 3×3 cube. The output includes the grip, named stages and every turn through the solved cube. Both the temporal policy and the legal-stage search can be run locally with the project dependencies.

## Try one scramble

From the human_style_planner directory, run either command.

```sh
python temporal_planner/beam.py --scramble "L2 D' B' U' R' F2 B' R D2 F U2 F2 R2 D L2 D' B"
python temporal_planner/solve.py "L2 D' B' U' R' F2 B' R D2 F U2 F2 R2 D L2 D' B" --json
```

The first uses model scores at each stage of a width-three beam. The second chooses among completed solutions. Both use move probabilities learned from recorded human solves, with distinct people assigned to training and test. The probability model receives only the board in the current grip and up to ten earlier actions, including grip changes. The board and past actions are recomputed for an entire generated path. A check independently sums the selected beam path’s predicted log probabilities, including its initial rotation, to verify that the beam carried the correct history across stage boundaries.

### Identical complete candidates

For each of the 240 published competition starts, generate a pool using six different cross colors. With each color, run the same legal stage solver using either fewest turns or the frozen four-turn frequency prior. The two generators share the exact short-cross proposals, beam width three and two variants. Deduplicate by cross and complete sequence. All scoring methods see the same pool. Each path is replayed both in the original frame and from the displayed instructions. This experiment isolates the final ranking decision, with a finite pool influenced by the two classical generators.

The shortest baseline chooses the fewest face turns in the pool. The four-turn frequency baseline uses the average initial-frame move surprise plus 0.005 times the number of turns. For a board-based model or the ten-action frequency baseline, take equal weights on this initial-frame surprise and the model’s average surprise in the held grip, retaining the same length penalty. These weights were inherited from the earlier planner. The style endpoint is the mean log probability per canonical face turn under a separate evaluator trained on other people. Larger scores indicate moves the evaluator considers more typical.

### Stage-guided search

All new beam arms use the same short-cross and CFOP candidate rules, width three and two variants. Partial branches use the same score as completed plans, with a length penalty on emitted turns. The ranker uses the predicted action distribution alone. The judge sees only completed trajectories and never participates in search. The partner arms compare the same single graph with messages between pieces that share the two edge colors, false partners of identical degrees, and its unmodified base. The two effects arms additionally simulate all 27 possible next actions and apply the same validation-calibrated correction to the graph and tree models. The number of evaluated branches can differ because each model prunes independently. The older single-network planner additionally used its remaining-work head and is labeled as a historical comparator. The frozen frequency-only planner has no remaining-work estimate. Graph links are rewired in the topology control, retaining piece degrees and parameter counts. The tree controls use the same piece features, and the tree with neural context also receives the same temporal network and learns its own validation mixture. The same benchmark has been examined in prior rounds. Confidence intervals are paired over the 240 starts, each from a distinct competition.

## Reproduce

```sh
python temporal_planner/full_plans.py generate
python temporal_planner/full_plans.py compare
for arm in physical original rewired ngram tree_counts tree_context effects_physical effects_tree partners false_partners partner_base
do
  python temporal_planner/beam.py --manifest data/wca_benchmark.jsonl --model "$arm" --out "temporal_planner/guided/$arm.jsonl"
done
python temporal_planner/score_guided.py
python temporal_planner/cold.py
```

Per-start trajectories and summary tables accompany each mode. Warm timing excludes model loading, verification and evaluation. Cold timing launches a new Python process for each of 12 benchmark scrambles and includes initialization, search, validation and serialization. Machine contention can change timing. The same complete-solve experiment can be run without any Google Cloud account.

