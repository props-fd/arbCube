# Scoring a candidate move from both ends

Apply a candidate move and observe the separate corner and edge pattern distances. Then invert that whole board and observe the distances of its outgoing moves and their children. Inversion exchanges the start and goal of a path in the move group. The model sends messages back from these two perspectives and combines them when scoring the candidate move. It receives no distances from the full-board labeling oracle.

The shared perceptron observes the same 49 pairs per candidate and the same deterministic lower bound. The rewired graph shifts the second-turn messages between branches while preserving the deterministic bound. The classical rule and classifier also see the underlying distance observations. Every trained configuration is evaluated at its minimum validation cross entropy. The original split file supplies the exact list of optimal commands for evaluation.

From the performance directory, run the following commands with PyTorch, NumPy, SciPy and scikit-learn installed, plus a C++17 compiler. The training run recorded here uses seed 6743, 12 epochs and batches of 256.

```sh
python dual/prepare_dual.py --drill-dir .. --out dual/data
python dual/worker.py --device cuda --epochs 12 --out dual/run
python dual/dual_controls.py --data dual/data --out dual/controls
```

The extractor enumerates the corner and edge projections only. It checks that inversion is an involution, preserves all individual distances, and reproduces every node observation from the original forward tree. [Training artifacts](../cloud/vertex/result/dual)
