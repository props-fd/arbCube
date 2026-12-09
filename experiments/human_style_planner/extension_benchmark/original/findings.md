# Results on the original 240 scrambles

All 28 workflows passed independent replay on all 240 starts, in at most eight printed instructions. Exactly 6,720 complete paths are represented in the per-solve table. The released evaluation uses the original 240 World Cube Association competition scrambles.

| Search and predictor | Canonical style ↑ | Emitted style ↑ | Printed turns |
|---|---:|---:|---:|
| Rule-based CFOP | -1.823 | -1.877 | 65.78 |
| Move-frequency beam | -1.662 | -1.694 | 59.96 |
| Original sticker graph | -1.636 | -1.661 | 60.34 |
| Original tuned gradient-boosted trees | -1.608 | -1.638 | 61.48 |
| Physical cubie graph | -1.642 | -1.676 | 61.55 |
| Rewired cubie graph | -1.670 | -1.700 | 61.14 |
| Piece-feature trees, graph search settings | -1.665 | -1.697 | 60.90 |
| Piece-feature trees, earlier tree settings | -1.652 | -1.686 | 61.12 |
| Cubie graph with delayed pruning | -1.619 | -1.652 | 64.86 |
| Cubie graph and fixed-frame prior | -1.597 | -1.601 | 66.47 |
| Piece-feature trees and fixed-frame prior | -1.606 | -1.611 | 67.01 |
| Fixed-frame prior alone | -1.561 | -1.561 | 69.81 |

With identical standard search the physical cubie graph gained 0.028 nats per turn over its rewired control (paired 95% interval 0.007–0.050) and 0.023 over feature-matched trees (0.002–0.045). The latter contrast was 0.022 on the emitted path (−0.002 to 0.045). Compared to the earlier tuned tree settings, the graph gained 0.010 (−0.012 to 0.032) over the new piece-feature trees and lost 0.034 (−0.058 to −0.011) to the original trees. These are pointwise intervals conditional on each fitted model.

A blend with the fixed-frame frequency prior increases the cubie graph’s likelihood and its solution length. The same prior alone averages 3.33 additional turns and a higher style score. This illustrates the tradeoff between probability per turn and the length of a complete plan. For original labels, exact paired values, alternative search rules and resampling details see the [entire table](paired.csv) and [method guide](README.md).
