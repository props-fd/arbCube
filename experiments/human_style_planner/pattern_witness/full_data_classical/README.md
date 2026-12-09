# Classical move ranking with the full training pool

The classifier scores 18 first turns for a fixed target on a 3×3×3 cube. The target consists of the four edges of a cross and one specified adjacent corner–edge pair. A turn is correct when it starts any shortest path to that target. The score is a linear combination of the same 27 per-move statistics in `classical_witness.geometry`, computed from the same five-piece pattern tables and two-turn lookahead available to the neural models.

The classical model uses the 69,999 non-solved base states and all 130,000 additional training states, with their complete sets of optimal turns. Every full-batch optimization step visits every training state. The previously frozen graph model used the same 199,999-state pool and sampled 48,000 states per epoch. We centered the move features within each state, scaled them using training data and fitted five conditional logistic rankers. Three used uniform target mass over all optimal moves with L2 regularization of 0.0001, 0.001 or 0.01. Two maximized the total probability assigned to the optimal set with regularization of 0.001 or 0.01. All five reached the specified maximum absolute gradient of 0.00002. The implementation whitens the inputs to improve numerical conditioning while preserving the penalty in the original standardized coordinates. Stored coefficients apply directly to the original 27 raw features.

Validation used 4,000 separate states. Maximum top-one accuracy, breaking ties by minimum cross-entropy, selected uniform-optimal targets and 0.0001 regularization. The selection by the graph model's cross-entropy objective alone chose the same model. The five validation accuracies ranged from 98.075% to 98.325%. The graph checkpoint was frozen before this comparison.

| Evaluation panel | States | Classical accuracy | Graph accuracy | Paired graph gain in percentage points (95% interval) |
|---|---:|---:|---:|---:|
| Official scrambles from 4,757 competitions | 6,492 | 96.49% | 97.52% | +1.03 [0.62, 1.47] |
| Independent uniform projected states | 12,000 | 96.58% | 97.30% | +0.72 [0.41, 1.03] |
| Small official benchmark | 240 | 97.92% | 99.17% | +1.25 [−0.83, 3.33] |

The graph made 161 errors on the larger competition panel, compared with 228 for the full-data classical ranker. On the 1,406 competition scrambles whose optimal opening needs at least nine turns, the graph got 1,340 correct and the classical model got 1,303 correct, a gain of 2.63 points [1.28, 3.98]. On the 2,705 uniform states in that distance range, the gain was 0.85 points [−0.15, 1.85]. Intervals use the same 5,000 paired bootstrap draws as the main experiment, resampling competitions for official scrambles and individual states for the uniform panel. The small official and uniform panels use the same previously generated test examples as the main evaluation.

## Reproduction

Run these commands from the `pattern_witness` directory after generating its training features and uniform evaluation rows. The two cache directories are local scratch paths. The output directory contains fitted weights, validation comparisons, paired intervals and per-state predictions with exact optimal-move masks.

```sh
python full_data_classical/make_summaries.py --cache /tmp/witness-cache --work /tmp/witness-linear
python full_data_classical/fit_linear.py --cache /tmp/witness-cache --work /tmp/witness-linear --out full_data_classical/results
python full_data_classical/compare.py --cache /tmp/witness-cache --work /tmp/witness-linear --out full_data_classical/results
```

For each state, compute `geometry(x) @ weights["selected"]` and choose the highest-scoring move. The checkpoint `weights.npz` also records every candidate's coefficients ordered as in `fit.json`. Evaluation files name the larger competition panel `extra` and the 240-scramble benchmark `official`, following the upstream cache conventions.
