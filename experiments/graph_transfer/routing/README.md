# Learning a turn’s directed sticker-copy graph

A move transfers a color from one physical sticker location to another. If a receiver attends to its true sender, its output color is the sender’s input color. The ground-truth sender ID is hidden during fitting. We minimize the negative log of the combined attention on all candidates whose current color matches the observed next color. This deals with indistinguishable colors on different stickers. The source set contains 768 distinct scrambled 3D states (24-turn source walks); 256 disjoint states provide a post-training diagnostic. Source and target use the same signed axis convention. The output layer carries colors directly, so it can handle six, eight or ten colors without resizing learned parameters.

The source of the 3D simulator is the included arbCube archive. All fitting is in CPU PyTorch with fixed 140-step AdamW schedules and seeds 0, 1 and 2. The target is tested exhaustively on every legal action. The symbolically supplied parts of a move are the action vocabulary, moved layer, signed coordinate frame and unaffected stickers outside that layer. Neither evaluation nor planning tunes the models.

## Two different candidate graphs

1. The initial block graph supplies the fact that coordinates outside the rotation plane are held fixed. Each block contains all candidate senders in that coordinate slice. The query and key networks must select the correct source. The analytic control uses the planar rotation directly. Reversing the direction descriptor only during fitting creates a negative control with a valid, systematically wrong learned simulation. [Protocol](protocol.md) · [Observed color losses, recovered edges, solve counts](results/metrics.json) · [All returned words including rejected candidates](results/paths.jsonl)
2. In the whole-layer follow-up we opened all candidate edges on that layer. Each endpoint supplies its two signed in-plane coordinates to the query/key network. A new scalar parameter multiplies the sum of squared coordinate differences outside the plane. The sign and magnitude of that parameter are learned only on 3D observations. Its fitted values were −1.07, −1.14 and −1.20. Both the hard-mask and soft-edge variants select exactly the correct 48 and 120 target permutations. Setting the new weight to zero, or fitting a model with the weight fixed at zero, leaves all source actions intact. Both yield 1,008/3,888 correct active senders in 4D and 2,520/35,640 in 5D, with zero exact target action permutations. The shared coordinate-difference feature lets the network extrapolate to additional axes. The theory of 90° turns was not an unknown physical law in this experiment. [Follow-up design](unmasked_protocol.md) · [Detailed results](results/whole_layer.json) · [All learned-planner paths](results/whole_layer_paths.jsonl)

## What solving tests

Hard attention picks one sender for each receiver. We explicitly check that each action is a bijection before constructing a predecessor table up to two turns from the goal. No engine state transition is called within the planner; its inputs are the goal, the scrambled sticker string and the frozen network’s predicted permutations. The scorer used in this planning experiment is a plain count of goal-colored stickers. Failure includes budget exhaustion and any candidate that fails independent replay. The positive result concerns the learned transition function; the goal heuristic is explicit. The 91/128 and 103/128 success counts on the fixed four- and five-dimensional suites only describe this beam width and depth cap.

With the same trained operator and planner, the seed-zero block and whole-layer variants produce identical full paths to the analytic control. On the 256 starts, the backwards-trained model reports 194 apparent completions. Zero survive independent physical replay. The JSON distinguishes model-predicted words from verified solutions.

## Reproduction

From the graph_transfer directory in arbCube run the following commands. The plotting script generates the attention comparison from the fitted checkpoint for a specified 5D sticker.

```sh
python routing/run.py
python routing/unmasked.py
python routing/figure.py
```
