# Source-only patch graph controls

The experimental unit is a held-out six-turn puzzle. Use all 128 shared 4D cases and 128 shared 5D cases. Beam width four, horizon eight, no exact suffix. No target labels, searches, or tuning enter training or model selection. Freeze the three source initializations (0, 1 and 2).

Train the source patch model separately with the correct grid, a fixed rewired grid, or identity aggregation (self only). Change only the normalized neighborhood matrix. All runs use the same 16,384 source puzzles, 2,048 validation puzzles, inverse-walk labels, epochs, optimizer, data order and initialization for each seed. The inherited grid checkpoints implement this exact procedure. The rewire conjugates the grid adjacency by the node permutation in rewiring.json, preserving every position's degree, the unlabeled graph, edge weights, and connectivity. The identity condition still applies both learned message matrices to node-local features; its duplicate input is a capacity limitation. The rewired control has an identical computation graph and avoids that limitation.

Compare true versus rewired target solve rates separately in 4D and 5D (primary). Compare true versus identity as a second diagnostic. Compute paired percentile intervals across 10,000 independently resampled endpoints within dimension, keeping the three runs for each endpoint together. Record all three seed-specific counts and full solutions per endpoint. Three fixed seeds and one fixed rewiring limit generalization.

A secondary source reference repeats the matched evaluations on the 128 held-out 3D starts in the inference interventions study. This makes the full-solve training-dimension comparison visible alongside source validation loss.
