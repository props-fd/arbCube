# Passing messages backward through a legal search tree

Given a 3×3 scramble, recommend a first turn that starts a shortest extended cross. The six target pieces include the four down-cross edges, down-front-right corner and front-right edge. A practice tool then completes the remaining cube with the same deterministic stage solver for every ranker.

## Architecture

The **Continuation-Tree Graph Neural Network** constructs the legal forward search tree to a depth of three face turns. The first level has 18 possible turns. Each one has 15 second turns, each with 15 allowed third turns. Consecutive turns of one face can always be replaced by a single turn or cancelled. All candidates use the same 4,050 leaf proposals. The tree is intentionally unrolled, allowing two distinct paths to reach the same physical state.

The heuristic at each leaf reads the same fifteen exact four-piece pattern distances. A count table learns how much distance typically remains beyond the largest of these distances, conditioned on how many subsets are at the largest and second-largest distances. The table fits only 20,000 independent generated states. Its hierarchical smoothing shares evidence across neighboring count bins. At each second-turn node we summarize the best, second, fourth and median calibrated values over legal third turns, with corresponding admissible lower-bound summaries. A shared neural function encodes these summaries, the second-turn state, and the first-turn state. Mean, channel-wise maximum, and temperature-controlled log-sum-exp messages aggregate over **only the 15 children of the proposed first turn**. A residual movement score is added to a common fixed baseline.

The nonlinear representation is learned on another 49,999 exact, nonterminal positions. Root labels assign equal probability to all optimal first turns. Four thousand validation examples select model widths and training epochs by cross-entropy. The earlier 6,492 competition starts from 4,757 competitions are reused for final comparisons. The number of correct recommendations is compared within the same scramble, with 95% intervals obtained by resampling whole competitions. This is iterative exploratory development on previously evaluated panels.

The flat model sees all observations in a fixed array. The move-shared perceptron separately applies the same weights to each first turn's concatenated 15 successors. A stronger variation sorts the 15 successors by their best calibrated leaf distance before flattening, retaining all channels together. The rewiring control permutes which pooled second-turn messages reach each candidate while preserving the number of messages and its original fixed prior. We also evaluate a rank-based pooling variant using the second- and fourth-ranked channel values. The non-neural ranker aggregates the same summaries using min, soft-min and mean. It fits a regularized linear score with three validation-selected penalties; a separate histogram boosted-tree comparator receives the same aggregate features. The flat network has more parameters than the graph, and all primary neural families train on the same 49,999 rows.

## Results

| Ranker | Optimal first turn on 6,492 competition starts | On 5,048 starts requiring at least eight turns |
|---|---:|---:|
| Learned linear classical score, one turn | 65.51% | 64.60% |
| Learned linear classical score, two turns | 75.89% | 71.81% |
| Learned linear classical score, three turns | 88.65% | 85.54% |
| Boosted trees, three turns | 88.42% | 85.32% |
| Standard flat multilayer perceptron | 88.34% | 85.26% |
| Move-shared multilayer perceptron | 88.77% | 85.78% |
| Move-shared perceptron with sorted successors | 90.00% | 87.22% |
| Continuation tree with rewired learned messages | 87.89% | 84.65% |
| Continuation-Tree Graph Neural Network | 90.37% | 87.72% |

Three-turn message passing reached **90.37%**, 11.20 percentage points above the earlier two-turn graph (79.17%). Matching lookahead and candidate evidence is important. The gain over the three-turn linear classical score was 1.73 points (95% paired competition interval 1.16–2.30), the gain over the flat perceptron was 2.03 points (1.35–2.72), and the gain over the ordinary move-shared perceptron was 1.60 points (0.98–2.24). Sorting successors for the move-shared perceptron closed most of its gap. Its 0.37-point difference from the graph had an interval of -0.09 to 0.84.

**Which connections matter?** The trained graph reached 90.37% against 87.89% for the degree-preserving rewired network (2.48-point difference, 95% interval 1.78–3.18). Rewiring moves 259 of 270 learned continuation messages to the wrong first-turn parent and keeps 11 attached to their original parent. It leaves the deterministic prior and each first move’s explicitly supplied features intact. As a separate invariance check, shuffling sibling order independently beneath each *correct* parent changed zero of 240 test winners (largest absolute logit difference 0.00000191). A correct parent is informative; sibling ordering is irrelevant to mean, max and log-sum-exp graph aggregations. The three-ply histogram boosted-tree score was 88.42%, 1.96 points below the graph (1.29–2.61). [Routing audit](results/routing.json)

Training the same graph family at one, two and three plies led to 65.77%, 76.19% and 90.37% on the WCA panel. Each depth uses a separately trained selection; the one- and two-ply variants use width 12. The earlier 79.17% two-ply model was a different pattern-overlap architecture. Looking ahead further supplies thousands more pattern evaluations and accounts for much of the improvement.

With 2,161 trainable parameters the selected graph used width 20 and six training epochs. The flat network had 477,906 parameters. The width-12 graph had 913 parameters. At width 12, its validation cross-entropy was 1.831, 1.512 and 1.129 at depths one, two and three. At depth three increasing width to 20 gave 1.127. The separate order-statistics pooling run (only 18,000 fitting examples) gave 1.132. These are single-seed architecture comparisons.

All five primary methods found a shortest extended cross on all 240 benchmark scrambles within 256 expanded states. All 240 graph-guided paths continued with classical stages and replayed to the solved cube. They averaged 55.22 turns. At 32 expansions the graph reached 189/240, the linear classical model reached 189, the flat network 190, the shared network 191 and the sorted shared network 189. The graph averaged 22.82 expanded states versus 23.77 for the linear classical ranker, 23.51 for the flat network, and 23.23 for the sorted shared network. A single expanded state involves up to 4,050 additional leaf evaluations, so expansion counts alone do not measure total computation.

[Official paired comparisons](results/summary.json) · [Per-scramble decisions](results/per_start.csv) · [Capped search](results/search.json) · [Full turn sequences](results/full_plans.jsonl)

## Reproduction

From the human-style planner directory, use the Python experiment dependencies, a C++17 compiler and Node. Cached tensors take about 600 MB. Preparing the cache generates exact labels for the official comparison and reuses the original caches as written by the first command. The learning curve during each run, selected checkpoint and trained weights are archived in the results directory.

```sh
python cross_transfer/prepare.py --cache /tmp/cross-cache
python search_backup/features.py --cache /tmp/cross-cache
python search_backup/train_tree.py --cache /tmp/cross-cache --kinds classical --depths 1 2 3
python search_backup/train_tree.py --cache /tmp/cross-cache --kinds flat shared sorted_shared --epochs 6 --width 20
python search_backup/train_tree.py --cache /tmp/cross-cache --kinds shared sorted_shared --epochs 9 --width 48
python search_backup/train_tree.py --cache /tmp/cross-cache --kinds tree rewired --epochs 6 --width 20 --device mps
python search_backup/train_tree.py --cache /tmp/cross-cache --kinds tree --epochs 6 --width 12 --depths 1 2 3
python search_backup/train_tree.py --cache /tmp/cross-cache --kinds order_tree --epochs 6 --width 12 --limit 18000
python search_backup/boosted.py --cache /tmp/cross-cache
python search_backup/assess.py --cache /tmp/cross-cache
python search_backup/solve.py --cache /tmp/cross-cache
python search_backup/checks.py --cache /tmp/cross-cache
python search_backup/routing_check.py --cache /tmp/cross-cache
python search_backup/solve.py --solve "R U2 F2"
```

PyTorch supports CPU, local Metal and CUDA for the train command. The deployed search runs on CPU. The independent geometry check compared 8,640 second-turn neighborhoods and 129,600 third-turn leaves against individually applying all legal moves. Shortest-path pruning uses admissible pattern distances. Each returned complete sequence is replayed on all 54 original-frame stickers.

