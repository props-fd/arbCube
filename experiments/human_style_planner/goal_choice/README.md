# Choosing a cross color and a first pair

For each scrambled 3×3 cube, choose one of six cross faces and one of four adjacent corner–edge pairs. The shortest exact solution for that six-piece goal measures the opening length. Any goal tied at the minimum over all 24 counts as correct. A whole-cube rotation puts each candidate in the common down-front-right frame. Only 13.96% of goals are optimal on average across the 1,600 official starts.

Each of 4,000 simulated training boards supplies 24 exact target distances. We used 640 validation boards to select checkpoints by mean squared distance error. The 1,600 competition boards and separate 240 benchmark starts were split as whole boards. A geometry check reconstructs the oriented cubies from all 54 stickers in each frame. On a winning goal, classical search certifies a shortest prefix and the same stage planner produces the rest of the solve.

| Model | Optimal goal on 1,600 official starts |
|---|---:|
| Fixed down cross and front-right pair | 13.94% |
| Shortest four-piece lower bound | 67.31% |
| Standard flat perceptron | 68.06% |
| Move-shared perceptron | 78.38% |
| Two-layer pattern-overlap graph | 77.13% |
| Rewired two-layer graph | 75.25% |
| Gradient-boosted trees on raw distances and summaries | 80.56% |
| Same trees with frozen flat perceptron | 81.50% |
| Same trees with frozen move-shared perceptron | 84.13% |
| Same trees with frozen typed graph | 84.63% |
| Same trees with frozen rewired graph | 84.56% |

All four pretraining variants read the same 19-by-15 exact four-piece distance tensor and expose nine additional score summaries to the trees. Tree size was selected from 15 or 31 leaves and 80 or 200 iterations. The neural ablation compares 16 channels and one graph update with 32 channels and two updates, changing both depth and width. On the 1,600 boards the graph-augmented tree selected an opening within one turn of the optimum 99.50% of the time. It gained 4.06 points over trees alone (paired 95% competition interval 2.56–5.66) and 0.50 points over the analogous shared-perceptron tree (-0.56 to 1.61). Its close agreement with rewiring limits any claim about physical overlap edges. All tested planners solved all 240 full scrambles. The graph-augmented tree averaged 53.64 turns, the tree alone 53.55 and the fixed goal 55.12.

No rotated full test board appeared in fitting. Individual projected inputs sometimes repeat. Removing whole boards with any repeated fitted or validation input leaves 1,511 of the 1,600 competition boards. The same three hybrid methods (physical graph, shared perceptron, rewired graph) scored 84.51%, 83.98%, and 84.45%, respectively. Trees alone scored 80.61%. Both official panels include prior project evaluation cases.

[Scores and paired intervals](results/metrics.json) · [Split audit](results/split_audit.json) · [Complete solutions](results/full_plans.jsonl) · [End-to-end metrics](results/full_summary.json)

From the human-style planner directory:

```sh
python goal_choice/checks.py
python goal_choice/goals.py --cache /tmp/cross-goals
python goal_choice/fit.py --cache /tmp/cross-goals --mode net --epochs 14
python goal_choice/fit.py --cache /tmp/cross-goals --mode tree
python goal_choice/evaluate_choices.py --cache /tmp/cross-goals --full
python goal_choice/split_audit.py --cache /tmp/cross-goals --base-cache /tmp/xcross-four --results goal_choice/results --out goal_choice/results/split_audit.json
python goal_choice/evaluate_choices.py --solve "R U2 F2" --method tree_typed_graph
```

The split audit uses the encoder cache created by `python cross_transfer/prepare.py --cache /tmp/xcross-four`. Live solving uses the archived fitted predictors and builds compact distance tables as needed.

With six five-piece tables, the classical ranker and graph reached 1,600/1,600 and 1,599/1,600 with matched goal calibration. [Stronger representation, calibration and complete paths](../goal_witness/README.md)
