# Four-dimensional training with tens of thousands of puzzles

For each side length we generate 131,072 distinct four-dimensional sticker states. The first 32,768 states form the smaller training set. All four sizes use the original generator: a random walk of 4 to 12 uniformly selected legal, all-layer quarter-turns with immediate inverses excluded. The training labels accept an inverse turn when all later turns in the generating walk commute with it. Each target record is one endpoint with one or more accepted actions. The simulator generates these labels without recording demonstrations in four dimensions.

Each size excludes all original target training and diagnostic endpoints, all original pilot and test endpoints, and the current held-out test set before generating training examples. State digests use SHA-256 of the unsigned eight-bit sticker array in fixed simulator order. The results folder stores both the ordered compressed digests and generation manifests. Source fits, target fits, and full-solve evaluation use separate code and artifacts.

The Three-Dimensional Pretrained and Fine-Tuned Graph Neural Network starts from its size-matched three-dimensional model for the corresponding seed. The Four-Dimensional Trained-from-Scratch Graph Neural Network starts from the original random weights for that seed. Both models update all 1,464 parameters at a fixed Adam learning rate of 0.003 and batch size 64, using the same initial four-dimensional optimizer state, target labels, and sample order. Three paired fits use seeds 11, 29, and 47. Checkpoints are determined by counts fixed before the test results.

| Unique target states per size | Presentations per fit | Adam updates | Data schedule |
|---:|---:|---:|---|
| 32,768 | 32,768 | 512 | One shuffled pass |
| 32,768 | 131,072 | 2,048 | Four shuffled passes over the same set |
| 131,072 | 131,072 | 2,048 | Four independently shuffled blocks of 32,768 distinct states |

The two 2,048-update schedules process *identical examples in identical order* through the first 512 updates. Their fitted weights after this first block are checked for exact equality. In the remaining three blocks, the same within-block permutation controls minibatch order. The smaller condition revisits the first block while the larger condition sees each of the other three blocks once. The seed used to generate block index `b`, starting at zero, is `197628 + side + 10000*b`. Each new block excludes all states already seen.

Generate the held-out test manifests first. From the scaled study directory, the commands below reconstruct the target features and model weights. The second command for each data schedule additionally requires the three-dimensional checkpoint files under `source/`. NumPy float32 features are generated in small batches to a temporary, reusable disk cache. Use `--cache /path/to/cache` to specify another location. The models' portable NumPy checkpoints contain the shared graph readout weights. See the parent study for sticker geometry, the graph feature reference, and source demonstration provenance.

```sh
python target.py --method scratch
python target.py --method transfer
python target_fresh.py --method scratch
python target_fresh.py --method transfer
python audit_targets.py
```
