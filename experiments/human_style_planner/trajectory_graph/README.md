# Stage-conditioned next human move prediction

We trained five variants on the same 283,146 human actions, athlete and starting-position split, batches, prior and supervision. Each sees the oriented 20 pieces, 96 pair-alignment flags, centers and four prior actions. Each learns seven stage-conditioned action distributions. The stage is supplied as an auxiliary training label. Inference averages the action predictions using the model’s own stage probabilities. Every arm ran seven complete epochs (2,583 updates) on the local Apple GPU, with width 24 and seed 91. A fixed sample of 8,192 out of 94,296 available validation actions selected checkpoints by log loss. The physical graphs learned one or two rounds of messages on 24 corner–edge relationships. The flat perceptron processed all observables directly. A local control updated each piece alone.

| Predictor | Parameters | All 108,566 actions | 66,671 direct turns on unfamiliar boards |
|---|---:|---:|---:|
| Flat perceptron | 358,543 | 74.58% | 73.82% |
| Local per-piece network | 307,847 | 74.32% | 73.67% |
| Rewired graph, one round | 381,135 | 74.20% | 73.47% |
| Physical graph, one round | 381,135 | 74.28% | 73.51% |
| Physical graph, two rounds | 383,631 | 74.90% | 74.17% |
| Historical boosted tree with action context | | 72.04% | 70.21% |
| Historical graph with similar-action retrieval | | 76.01% | 75.07% |

The deeper graph had the lower validation loss and gained 0.32 points over the matched flat perceptron on all test actions (paired 95% athlete interval 0.10–0.49). Increasing from one to two rounds gained 0.62 points (0.37–0.74). This experiment includes a one-round rewired control. The difference between two physical rounds and one rewired round combines changes in both wiring and depth. The earlier retrieval system remains stronger.

```sh
python trajectory_graph/prepare.py --out /tmp/move-data.npz
python trajectory_graph/train.py --data /tmp/move-data.npz --out trajectory_graph/results --configs flat:24:91 graph:24:91 local:24:91 deep:24:91 rewired:24:91 --epochs 7 --batch 768 --device mps
python trajectory_graph/compare.py --data /tmp/move-data.npz
```

For machines with another backend, `--device cpu` and `--device cuda` are also supported. [Validation-selected test comparisons and paired intervals](results/metrics.json) · [Aligned test predictions](results/predictions.npz)
