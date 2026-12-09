# Does correct parent–child routing help across independently trained models?

We fixed the selected physical tree (width 20), its matched rewired control (width 20), and the strongest sorted move-shared multilayer perceptron (hidden width 96, specified by `--width 48`). Each received the original train/validation split and identical inputs, loss, optimizer and schedule within its model family. New seeds 719 and 720 change both random initialization and training order. Seed 718 is the original run. The graph and rewired control use the same training batches within each seed. Rewiring uses the same fixed permutation for every seed. The study varies model fits and keeps the alternative adjacency fixed.

The physical and rewired graphs each receive 1,176 updates, six epochs of 196 minibatches. The sorted MLP receives its original, more generous nine-epoch budget of 1,764 updates. All fits use their lowest validation-cross-entropy epoch. Graph seed 719 used the local Apple GPU. Seed 720 used CPU, as did the replicated perceptrons. We evaluate all seeds on CPU for consistent inference. All three models use identical legal three-ply evidence. After each fit was frozen we averaged the per-turn probabilities over the three seeds with uniform weights.

[Three-seed comparison and paired intervals](summary.json) · [Per-scramble correctness for the three seeds and ensembles](official.csv)

## Accuracy on 6,492 official competition scrambles

| Method | Seed 718 | Seed 719 | Seed 720 | Mean (sample SD) | Ensemble |
|---|---:|---:|---:|---:|---:|
| tree | 90.37% | 90.39% | 90.34% | 90.37% (0.02 points) | 90.40% |
| rewired | 87.89% | 87.99% | 88.06% | 87.98% (0.08 points) | 87.97% |
| sorted_shared | 90.00% | 89.90% | 89.71% | 89.87% (0.15 points) | 89.96% |

| Comparator | Graph-ensemble gain and competition-bootstrap 95% interval |
|---|---:|
| rewired | 2.43 points (1.71 to 3.12) |
| sorted_shared | 0.45 points (-0.03 to 0.90) |
| classical3 | 1.76 points (1.19 to 2.32) |
| boosted | 1.99 points (1.31 to 2.64) |
| flat | 2.06 points (1.38 to 2.77) |
| shared | 1.63 points (0.99 to 2.28) |

The graph, rewired graph and sorted network are three-seed ensembles. The classical comparators are deterministic fits, while the flat and ordinary shared networks in this table are their previously reported single-seed checkpoints.

## Reproduce

Use the cached arrays prepared by the parent experiment. The original seed's checkpoints remain adjacent in the main results directory. The following commands show the two additional fits with their original per-family training budgets.

```sh
python search_backup/train_tree.py --cache /tmp/cross-cache --out search_backup/replication --kinds tree rewired --depths 3 --seed 719 --device mps --epochs 6 --width 20
python search_backup/train_tree.py --cache /tmp/cross-cache --out search_backup/replication --kinds tree rewired --depths 3 --seed 720 --device cpu --epochs 6 --width 20
python search_backup/train_tree.py --cache /tmp/cross-cache --out search_backup/replication --kinds sorted_shared --depths 3 --seed 719 --device cpu --epochs 9 --width 48
python search_backup/train_tree.py --cache /tmp/cross-cache --out search_backup/replication --kinds sorted_shared --depths 3 --seed 720 --device cpu --epochs 9 --width 48
python search_backup/replication/compare_seeds.py --cache /tmp/cross-cache
```

A per-seed interval resamples whole competitions, maintaining paired decisions. The ensemble interval uses the same protocol on one frozen prediction per scramble and model. An additional exploratory interval resamples training seeds jointly with competition clusters. Three starting seeds offer limited resolution for estimation across future fits. Full-solve timings and sequences in the parent experiment continue to use its deployed single-seed checkpoint.
