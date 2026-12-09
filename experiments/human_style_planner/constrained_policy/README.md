# Can one recommended turn after another produce an optimal opening?

The puzzle is the down cross plus front-right corner–edge pair on an ordinary 3×3 scramble. A width-one planner takes a turn, rereads its state, and chooses the next turn, up to 16 times. All methods prevent immediate same-face repetitions and revisits to a previously observed six-piece position. The policy takes a visible one- or two-command finish when available before applying learned scores. Each model sees the same fifteen four-piece distance tables and the same 18 first and 15 second moves per branch. Exact labels only enter training and verification. If the greedy policy cannot finish the opening, the standalone program restarts from the input scramble with the common stage planner and records the fallback.

The primary endpoint is a completed opening having exact minimum length. First-turn accuracy and simply reaching the target within 16 turns are reported separately. Every reported path is archived. All 240 official benchmark starts also have full-cube continuations, named instructions and sticker replay. A separate higher-memory reference runs the original six five-piece tables through the same greedy protocol.

## Training and controls

The training split contains 50,000 distinct roots with exact distances after all 18 candidate moves, and the validation split contains 4,000 independent roots. An auxiliary experiment draws two first moves per training state, supervises all 15 legal continuations under each, and fits a compact neural predictor of remaining distance given the fifteen table values. This supplies 1,498,432 labeled successor examples after excluding the evaluation and validation roots. A further 112,316 validation examples were filtered against the fitted successor states. The fresh panel contains 3,000 long random scrambles, generated after model selection and filtered against previously used states and supervised auxiliary training successors. The 6,492 competition starts belong to 4,757 competitions and have been evaluated in earlier project rounds.

The raw graph embeds each first-move node and its second-move children and aggregates only legitimate continuations. Other trials vary hidden width, train against exact child distances, fit attention weights, or add an overlap-based update. The second architecture learns node-level probabilities for exact remaining distance. A graph sends parent context to each child and aggregates messages from those children. Its competitors include an unrestricted MLP, a shared MLP, a sorted shared MLP, boosted trees, and a validation-calibrated classical backup. These models all use the same frozen leaf estimator. The classical backup combines the best or soft-minimum descendant score with the parent's value. Both the trained graph and its same-width rewired control retain the same fixed backup before adding a learned correction. The rewired ablation scrambles learned child messages; its common handcrafted prior still has access to the true groups.

The raw families used ten epochs of 16,000 presentations from the 50,000-state pool. The second-stage heads used the same training budget. Graph training used Apple Metal, and the comparisons used the CPU or Apple Metal. Per-fit JSON files record gradients, optimizer device, parameters and validation curve. The checkpoint with the lowest validation move cross-entropy across graph architectures was frozen for official and fresh testing. The main outcome is paired by competition for official scrambles and by start on the random panel.

## Matched endpoints

Each entry counts a whole opening finished at exact minimum length. The middle column uses the 6,492 competition starts. The last uses 3,000 newly generated scrambles.

| Method | Competition | New scrambles |
|---|---:|---:|
| Raw message-passing graph | 67.64% | 67.77% |
| Selected graph with supervised leaf estimates | 70.58% | 70.07% |
| Sorted shared perceptron with same estimator | 70.98% | 69.73% |
| Flat perceptron with same estimator | 70.66% | 69.90% |
| Boosted ranker with same estimator | 67.93% | 67.23% |
| Calibrated backup with same estimator | 71.55% | 70.57% |
| Classical raw distance rule | 61.94% | 62.10% |
| Five-piece linear reference | 95.81% | 95.87% |
| Five-piece graph reference | 96.87% | 97.13% |

The graph, sorted shared perceptron and calibrated backup share the same trained leaf representation. On the fresh panel their respective shortest-opening rates were 70.07%, 69.73% and 70.57%. The corresponding paired graph-minus-backup difference was -0.50 points (95% interval -1.50 to 0.50). The large gain over raw distance features alone is substantially explained by better estimates at the leaves.

## Reproduction

Run from the human-style planner directory with the project environment. First generate the conventional five-piece training cache using the instructions in `pattern_witness/README.md`. This cache supplies exact off-line supervision and higher-memory reference models.

```sh
python constrained_policy/data.py --cache /tmp/xcross-five --output /tmp/greedy-cross --n 50000
python constrained_policy/fit.py --cache /tmp/greedy-cross --device mps --configs tree:24:1:311 attention:24:1:311 tree:12:0:311 overlap:24:1:311 rewired:24:1:311
python constrained_policy/fit.py --cache /tmp/greedy-cross --configs flat:24:1:311 shared:24:1:311 sorted:24:1:311 shared:48:1:311 sorted:48:1:311
python constrained_policy/classical.py --cache /tmp/greedy-cross
python constrained_policy/leaf.py --mode make --cache /tmp/greedy-cross --bank /tmp/xcross-five
python constrained_policy/leaf.py --mode fit --cache /tmp/greedy-cross --device mps
python constrained_policy/leaf.py --mode cache --cache /tmp/greedy-cross
python constrained_policy/fit.py --cache /tmp/greedy-cross --device mps --configs leaf_graph:24:1:311 leaf_graph:40:1:311 leaf_rewired:24:1:311
python constrained_policy/fit.py --cache /tmp/greedy-cross --configs leaf_flat:24:1:311 leaf_shared:24:1:311 leaf_sorted:24:1:311 leaf_sorted:48:1:311
python constrained_policy/leaf_controls.py --cache /tmp/greedy-cross
python constrained_policy/select_model.py
python constrained_policy/data.py --fresh --cache /tmp/xcross-five --output /tmp/greedy-cross
python constrained_policy/rollout.py --cache /tmp/greedy-cross --bank /tmp/xcross-five --full
python constrained_policy/decision_audit.py
python constrained_policy/checks.py --cache /tmp/greedy-cross
python constrained_policy/solve.py --scramble "U R2 F2"
```

[Validation choices](results/frozen_selection.json) · [Paired panel results](results/comparison.json) · [Complete sequences](results/full_plans.jsonl) · [Replay and oracle checks](results/audit.json)
