# Does the physical 3D patch grid improve hypercube solves after retraining?

A 3D patch model represents the nine cubies in a turned 3×3 grid. We tested which physical neighboring cubies need to exchange messages. Each source model received the same nine physical input features per cubie, and its weights were held fixed when solving 4D and 5D puzzles.

The **grid** connects adjacent cubies in the rotation plane. **Rewired** preserves every cubie's degree, the whole grid's abstract connectivity, and all normalized adjacency weights, while reassigning six of its twelve edges to different cubie pairs. **Self** gives each cubie its own hidden state as its incoming message. Each model learns its own message function from scratch. The identity case has two linear terms on the same input, which reduces its effective capacity even though all three models have 1,833 trainable parameters. The fixed rewired grid preserves the full architecture and provides the closest comparison. [Fixed design and pairing](protocol.md) · [Exact rewire](rewiring.json)

## Full-puzzle results

Counts are complete solves for source training seeds 0 / 1 / 2, each on the same 128 states within dimension. The difference averages the three seeds. The 95% interval resamples endpoints, retaining the paired results from every seed on each draw.

| Puzzle | Physical grid | Rewired | Self | Grid minus rewired, percentage points |
|---|---:|---:|---:|---:|
| 3D | 71 / 73 / 78 | 74 / 73 / 75 | 64 / 74 / 75 | 0.0 [−2.9, +2.9] |
| 4D | 58 / 67 / 71 | 58 / 69 / 67 | 53 / 69 / 55 | +0.5 [−4.2, +4.9] |
| 5D | 62 / 60 / 52 | 54 / 57 / 56 | 52 / 57 / 52 | +1.8 [−2.6, +6.0] |

The correctly wired cube model solves whole puzzles across dimensions with frozen weights. The model trained on a rewired graph does nearly as well. On these six-turn scrambles the intervals allow modest positive and negative effects of using the physical neighborhood. Against the self-only model, true-grid gains were +4.9 points in 4D (95% interval 0.0 to +9.9) and +3.4 in 5D (−1.3 to +8.3). Stronger separation would require a task or depth where the geometric neighborhood supplies information beyond the engineered cubie features.

A six-turn scramble in the 5D test was `ECD bCd aBe bCd ACE dAe`. The seed-zero rewired model returned `dAE ACe bCD aBE bCD ECd` from the scrambled sticker state. Replaying all six moves restores all 810 stickers. The success criterion was identical for every model. [This run and all its held-out 5D cases](results/5d_rewired_0.jsonl)

## Training and replay

We trained on 16,384 distinct 3D walk states and selected the checkpoint by cross-entropy on 2,048 disjoint 3D states. Each method used AdamW with learning rate 0.003, 16 epochs, a minibatch size of 256 and matching initial weights and minibatch permutations for each of three seeds. The preexisting grid checkpoints were used for the correct-layout comparison. Retraining grid seed zero regenerated all nine checkpoint tensors and buffers exactly. Validation losses for every epoch, SHA-256 input digests, final weights and adjacency matrices are included. Mean solve rates and intervals condition on these three source training seeds and the one specified rewiring.

We evaluated 128 unique scrambles at each dimension. Every scramble displaced a sticker from every axis. Search used a beam of four and a cap of eight quarter turns. Each trial contains the full start state, generating scramble, and complete solution or a recorded failure. Independent verification replayed all 1,134 successful solutions from 2,304 retrained-control attempts (435 in 3D, 371 in 4D and 328 in 5D). Correct-grid trials are shared with the companion intervention study. [Replay verification](results/replay.json) · [Matched trial counts and uncertainty](results/summary.json)

## Reproduce

From the arbCube repository root, after generating the shared target cases and the inference study's source cases and grid evaluations, run the following. Python, NumPy and CPU PyTorch are sufficient. Set the shell variable `study` to the directory containing `controls` before running the commands.

```sh
prior="$PWD/experiments/dimension_transfer"
archive="$PWD/cubetransfer.zip"
cd "$study/controls"
python train.py --prior-study "$prior" --archive "$archive" --topology self
python train.py --prior-study "$prior" --archive "$archive" --topology rewired
python train.py --prior-study "$prior" --archive "$archive" --topology grid --seeds 0
python evaluate.py --prior-study "$prior" --archive "$archive"
python evaluate.py --prior-study "$prior" --archive "$archive" --cases ../interventions/results/source_cases.jsonl
python summarize.py --prior-study "$prior"
python verify.py --prior-study "$prior" --archive "$archive"
```
