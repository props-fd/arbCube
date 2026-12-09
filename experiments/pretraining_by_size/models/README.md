# Paired training on the four-dimensional puzzle

The **Three-Dimensional Pretrained and Fine-Tuned Graph Neural Network** and the **Four-Dimensional Trained-from-Scratch Graph Neural Network** share one architecture. Each legal turn receives a 59-component vector of pooled messages from the puzzle graph. A shared nonlinear layer with 24 hidden units and a scalar readout give one score per turn. These two dense layers contain 1,464 fitted parameters in total. Training assigns higher scores to moves consistent with a demonstration or an inverse scramble.

## Three-dimensional training

1. Use records 0–511, indexed from zero, in the original Cross, First Two Layers, Orientation of the Last Layer, and Permutation of the Last Layer demonstration corpus, shard `training.0`. This archive contains solutions produced by a program implementing the human-designed method. Expand each half-turn into two quarter-turns. Sample three quarter-turn decisions uniformly without replacement from each solve, using the same record and time indices for all four side lengths. The logged solution suffix reconstructs each example from solved by inverse replay. On the ordinary side-three cube, check all 512 reconstructed starting states directly against the archived colors.
2. For other sizes, apply these same exterior turn words on the corresponding three-dimensional sticker puzzle. This projects the corner behavior to side two and lifts outer turns to sides four and five. Those examples describe the outer-turn subgroup. They provide no demonstrations of big-cube reduction or inner-slice methods.
3. Fit the network on the 1,536 demonstrated decisions for 12 epochs using Adam with learning rate 0.005 and batch size 64. Then fit for 12 epochs on 2,048 same-size three-dimensional generated examples mixed with 512 retained demonstration decisions, at learning rate 0.004. The generated walks draw from all legal layers, making inner slices available at side three and above. The source checkpoint is specific to side length and initialization seed.

## Matched four-dimensional training

For each side length, draw a single reproducible set of 1,024 distinct four-dimensional states. Each starts solved and takes a uniformly drawn number of turns from 4 through 12. At each step sample a uniformly random single-layer, single-plane quarter-turn, rejecting the immediately preceding turn's inverse. Exclude solved and duplicate endpoints. In a generated walk, reversing the final turn is an eligible label. Reversing an earlier turn is also eligible if it commutes with every intervening turn. A training label indicates a known way to undo a step. Optimality of those steps is unproved.

Fit each network at independent nested target budgets of 32, 256, and 1,024 states. The transferred version loads its entire three-dimensional checkpoint. The scratch version starts at the corresponding three-dimensional network's original random initialization. Both update all 1,464 parameters. Every pair uses a new Adam optimizer, the same shuffled training order, 20 epochs, batch size 64, and learning rate 0.003. Initialization and training order seeds are paired across methods at 11, 29, and 47. Each budget starts fresh from its respective initialization. The target training set is fixed across seeds. No validation states, demonstrations or search results are used to choose the four-dimensional checkpoints.

The per-size diagnostic set contains 256 disjoint four-dimensional endpoints from the same generator. Its top-move accuracy is the fraction for which the highest scoring move belongs to that endpoint's known inverse-label set. The full-solution experiment independently replays every returned sequence. It excludes all training and diagnostic four-dimensional endpoint hashes.

## Reproduce the checkpoints

From the experiment root, with NumPy and CPU PyTorch installed, run the command below after downloading the source dataset following the arbCube repository instructions.

```sh
python models/train.py --data ../../data/raw/cfop-v1/dataset/training.0 --sizes 2 3 4 5
```

Each `results/source_*_cfop_rows.json` records the exact source shard checksum, row numbers and expanded-move indices. `source_*_ids.txt` lists the demonstration examples and generated three-dimensional examples in training order. `target_*_ids.txt` lists the 1,024 four-dimensional training hashes followed by the 256 diagnostic hashes. The hashes represent the complete array of unsigned 8-bit sticker colors. Numeric checkpoints store their fitted weights for independent inference.

Run `python models/summarize.py` to reconstruct the diagnostic states, check portable checkpoint predictions, and rebuild `results/move_accuracy.csv`. Each difference is averaged over the three fixed initialization seeds. Pointwise 95% bootstrap intervals resample the held-out endpoints as paired units, conditional on those three seeds. The optional slices describe states whose known undo labels are exclusively outer-layer turns, exclusively inner-layer turns or include both.

## Exploratory optimizer-update control

The main 20-epoch schedule gives 20 updates at 32 examples and 320 updates at 1,024 examples. To assess the role of training duration, rebuild the 32-example experiment with 320 full-batch Adam updates for both initializations. The paired cases, optimization settings, evaluation split and three seeds are identical to the main 32-example experiment. Each initialization is restored from its original state and the first 20 updates are independently reproduced exactly against the original checkpoint. The results cover only these specified durations.

```sh
python models/exposure.py
```

The 24 checkpoints and per-endpoint diagnostic outcomes are under [exposure](exposure). The numerical comparison is in [move_accuracy.csv](exposure/move_accuracy.csv).
