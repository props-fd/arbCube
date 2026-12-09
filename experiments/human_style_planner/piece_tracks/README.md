# Following physical pieces across past turns

A reconstruction supplies the cube just before the next human action. Its preceding turns determine earlier board states exactly because every cube turn has an inverse. For this test, a temporal edge connects the same physical piece across the current board and four past boards. Whole-cube viewing rotations can move all pieces and all center colors, so the encoder identifies a piece by its absolute sticker colors. At each time it records the position and the orientation of the piece’s lowest-numbered color. Missing history is represented by a separate token. We independently reconstructed 6,522 five-board windows from the current board and earlier actions and compared all 20 piece tracks to the stored trajectories.

The **Spatiotemporal Piece-Tracking Graph Neural Network** learns a shared function on each piece's present and historical positions. A second set of messages connects the corners and edges that currently occupy adjacent pair sites. The readout also receives the held-frame centers and four earlier actions. The network predicts the next of 27 actions and has an auxiliary seven-stage classification head. A smoothed frequency model of the two previous moves supplies an initial action score. The control sends each historical sequence to a different present node of the same piece type via a fixed derangement: all 20 temporal links change and all edge degrees are preserved. Model width, initialization, presentations, sample order, spatial links and losses are matched.

We trained independent physical and permuted networks with 444,274 parameters, 12 epochs per arm on 283,146 training actions, batch size 1,024, AdamW and an auxiliary loss weight of 0.12. Each arm retains the checkpoint with minimum next-action log loss over the same 16,384 sampled validation actions. Then the validation cohort chooses a probability mixture between that checkpoint and the frozen ten-action Corner–Edge Pair Graph Neural Network on a grid from 0 to 1 in steps of 0.02. The test cohort does not choose epochs or mixture weights. At inference, scores require only the current board and preceding actions. For the classical count-plus-tree control, use arm `tree_counts` from the existing temporal-policy benchmark.

## Run

From the human-style planner project directory, run the following commands after installing its requirements. Training requires Apple Metal GPU support in PyTorch. Scoring and prediction run on CPU. A .pt state dictionary for the selected neural branch and the validation mixture in settings.json are sufficient for inference together with the frozen project dependencies.

```sh
python piece_tracks/train_tracks.py --root . --output piece_tracks/results
python piece_tracks/evaluate_tracks.py --root . --output piece_tracks/results
```

The experiment uses the original published athlete split. Each test decision receives equal weight. Paired uncertainty draws entire test athletes with replacement 8,000 times and accounts for their different numbers of decisions. A stricter slice excludes every board whose rotation class occurred in training, then retains only directly reported face turns with ten preceding unexpanded actions. The intervals condition on the fitted networks and the reused benchmark.

```python
from track_policy import TrackPolicy

policy = TrackPolicy(project_directory, weights_directory, "physical")
log_probabilities = policy.predict(held_frame_boards, previous_actions)
policy.close()
```

Each arm's fit record gives the Apple chip, PyTorch version, hardware backend, number of AdamW steps, elapsed training time, validation trace, device of the logits, loss, gradients and first-moment tensor, and maximum change in the output weights at the first update. These checks record the device that actually performed training.

## Results

On 108,566 actions from 65 held-out cubers, the physical tracking network alone reached 59.42% top-one accuracy, compared with 58.87% for the same network with permuted links. The paired gain was 0.54 percentage points (95% interval 0.15–0.70). On 66,671 direct face turns in rotation-novel positions the corresponding gain was 0.66 points (0.34–0.92). The stronger frozen graph, which explicitly models oriented colors and corner–edge contact, reached 75.29% overall. Validation assigned the tracking branch a 2% mixture weight and the permuted branch zero. The mixed physical model reached 75.286%, a change of −0.004 points (−0.032 to +0.035) over the frozen graph. There is evidence for physical tracking within the new architecture, while its predictions add little to the existing system.

Each Apple M1 Pro GPU fit completed 3,324 AdamW updates. The physical and permuted arms took 67.5 and 82.1 seconds, respectively, after preparation. Training ran in PyTorch 2.12.0 through Metal Performance Shaders. The standalone arms selected epoch eight. Validation, the action-wise scores and per-subset paired comparisons are included in the result files.


