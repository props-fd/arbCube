# Connecting color partners across the scrambled cube

Does identifying which currently separated edge belongs with a corner improve prediction of the next human turn? Both experimental policies extend the same frozen single-seed Corner–Edge Pair Graph Neural Network. Its original pairs connect adjacent positions. The added branch connects pieces by their center-relative colors wherever they currently sit.

The observed stickers identify and orient all 20 pieces. For each of 24 corner–edge identities, a learned message combines both pieces’ current locations, oriented colors, home identity embeddings, and current relative position. Messages are read in the held frame along with the two previous turns and the frozen network’s predicted stage probabilities. A zero-initialized output adds 27 scores to the base model’s logits. Stage labels, future turns, and athlete identities are unavailable at inference.

The control permanently permutes the 12 edge identities, replacing all 24 correct pairings. Corner and edge degrees, parameter count, input types, data order, base checkpoint, and initialization match. Both branches use AdamW with seven complete passes over 283,146 training actions. Each arm keeps the checkpoint with the lowest validation next-action log loss, including the epoch-zero base model. Test comparisons include feature-matched gradient-boosted trees and the frozen single graph. The trees in this experiment retain their original 328 board and history features.

From this directory, with the same dependencies as the main project, run the following command. The cube experiment directory is the one containing `model` and `data`.

```sh
python run.py --root /path/to/human_style_planner --output results
```

Inference uses class order URFDLBxyz with clockwise, half and inverse turns per face or rotation; history is chronological and pad ID is 27.

```python
from dynamic_policy import DynamicPolicy
policy = DynamicPolicy(root, "results", arm="physical")
log_probabilities = policy.predict(states, past_actions)
```

The action accuracy and negative log likelihood in `results/metrics.json` are evaluated on identical moves. The rotation-novel slice excludes states present in the training set under any of 24 proper cube rotations with color relabeling. The direct-turn slice contains source face turns prior to notation expansion. Intervals use 8,000 paired resamples of test athletes. They describe variation across people conditional on the fitted checkpoints.

## Measured next-turn accuracy

| Predictor | All 108,566 actions | 66,671 directly reported face turns on rotation-novel boards |
| --- | ---: | ---: |
| Base graph with true dynamic partners | 74.28% | 73.55% |
| Base graph with false dynamic partners | 74.27% | 73.49% |
| Frozen single base graph | 74.21% | 73.34% |
| Feature-matched gradient-boosted trees from the base study | 71.79% | 70.19% |

On the rotation-novel direct-turn subset the true-partner extension gained 0.20 percentage points over the frozen base (95% interval 0.11 to 0.39). Its gain of 0.05 points over false partners had an interval from −0.02 to 0.20. The additional branch improves prediction modestly. These data leave the specific contribution of connecting correct color partners unresolved. Both added branches selected epoch six and had 48,379 trainable parameters. These fits use a single frozen base checkpoint. The two-seed ensemble in the main study achieved higher overall accuracy.

The geometry audit sampled 1,075 held-out boards. All 25,800 correct partner links shared both edge colors, and 13,739 were physically separated. None of the 25,800 false links shared both colors.
