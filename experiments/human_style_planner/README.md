# Learning to plan a human-style Rubik’s Cube solve

Given a 3×3 competition scramble, this practice tool returns the starting grip, named stages, and every turn through to a solved cube. The revised Corner–Edge Pair Graph Neural Network reads the 20 movable pieces. A graph score, a move-frequency model learned from human recordings, and an exact cross-distance table guide a beam of legal stage continuations.

[Full report (8 pages)](report/report.pdf) · [Short report (3 pages)](report/summary.pdf) · [Illustrated article (HTML)](report/report.html) · [Executed notebook](tutorial.ipynb)

## Where the graph adds value

| Experiment | Matched result | Code and full sequences |
|---|---|---|
| Finish a two-face scramble one command at a time | On 12,600 moderate cases, 8,644 shortest solutions for the move-tree graph, 7,616 for the shared perceptron, 7,410 for boosting and 6,444 for the matched classical rule. Classical backtracking with the graph’s total piece-distance lookup allowance found 12,403. | [Training, comparison and complete sequences](restricted_drill/performance/route_policy/README.md) |
| Choose the first move for a cross and pair with compact models | 6,492 official starts, one-turn lookahead: 60.30% physical piece graph, 59.21% rewired, 56.81% boosted trees and 55.50% MLP. At two turns, the graph produced a shortest entire opening on 456/1,000 versus 265 for the tuned classical rule, 418 for validation-tuned boosting and 436 for the MLP. | [Compact cubie interactions](cubie_relations/README.md) |
| Choose a shortest move with four rotations of lookahead and generate full two-face solutions | On 12,600 decisions the move-tree graph reached 79.13%, the shared perceptron 76.59%, boosting 74.16%, and the classical rule 63.65%. On harder starts, the larger six-piece graph produced 7,317 shortest complete solutions out of 7,800, versus 7,209 for the matched classical rule. | [GPU experiments, full solutions and live solver](restricted_drill/performance/README.md) |
| Choose a legal command that starts a shortest full two-face solve | 60.23% graph, 58.90% shared MLP, 58.72% boosting and 52.82% classical pattern scoring on 12,600 board–rule combinations. The graph-assisted planner produced 398/512 shortest full solutions, versus 381 for classical, 395 for boosting and 396 for the shared MLP. | [Restricted full-cube drill](restricted_drill/README.md) |
| Keep taking the recommended turn with stronger four-piece distance tables | On 3,000 new scrambles the graph produced 2,102 shortest openings, versus 2,117 for a simple rule given the same trained successor estimates. | [Greedy openings and complete solves](constrained_policy/README.md) |
| Recognize a recorded human insertion on new cross colors | 85.10% graph and rewired graph, 84.69% shared MLP and 83.86% boosted inverse planner, tested on 1,208 decisions by 11 new cubers. | [Cross-color transfer](cross_color/README.md) |

## Higher-memory results and previous architectures

The strongest result is choosing an opening move for a fixed extended cross on a 3×3 cube. An opening solves four cross edges and a chosen adjacent corner–edge pair. Accuracy counts any move that can begin a shortest opening. Every model in the primary comparison sees exactly the same six five-piece tables and the same 15 legal second moves per candidate.

| Question | Result | Code, models and full sequences |
|---|---|---|
| Can messages between piece groups and turns identify the right move? | On 6,492 competition scrambles, 97.52% for the graph, 96.49% for a classical ranker fitted on the same 199,999 states, 95.56% for a standard flat perceptron, and 96.87% for a continuation-shared perceptron. On 12,000 independent positions, the graph scored 97.30%. | [Pattern–turn graph and matched comparisons](pattern_witness/README.md) · [Full solutions](pattern_witness/results/full_plans.jsonl) |
| Do messages need to follow legal sequences? | Correct parent–child connections beat rewiring by 2.28–2.48 points in three independent fits. The graph ensemble reached 90.40%, the rewired graph 87.97%, and the sorted shared perceptron 89.96%. | [Legal search-tree graph](search_backup/README.md) · [Three-seed replication](search_backup/replication/README.md) |
| Which pair is the cuber pursuing? | After two human turns the graph-based inverse planner recognized 93.37% of 3,319 targets, versus 92.05% for the flat perceptron, 92.71% for the shared perceptron, and 93.55% for boosted trees. Its boosted-prior version chose 71.47% correctly before the first turn. | [Human choices, data fractions and verified solves](intent_graph/README.md) |
| Which cross color and pair give the shortest opening? | Allowing 24 targets shortened openings. The four-piece graph-augmented tree chose an optimal target on 84.63% of 1,600 competition boards, versus 80.56% for trees and 84.13% for trees augmented by a shared perceptron. Six five-piece tables raised classical selection to 1,600/1,600 and graph selection to 1,599/1,600. | [Four-piece target selection](goal_choice/README.md) · [Five-piece tables and full sequences](goal_witness/README.md) |
| Does adding graph layers help ordinary imitation? | On 108,566 human actions, two message rounds reached 74.90%, one round 74.28%, and the matched flat network 74.58%. The earlier graph with retrieval remains stronger at 76.01%. | [Stage-conditioned models](trajectory_graph/README.md) |

The primary graph-guided search and matched classical methods solved all 240 end-to-end benchmark starts. Their full solutions averaged about 55 turns. A separate earlier Google Vertex AI Tesla T4 run evaluated the human pair-choice model. This wider architecture sweep used local Apple GPU and CPU resources. [Earlier T4 training record](pair_intent/vertex/README.md)

Run a full solution with the archived graph weights. The first command builds or reuses the exact distance tables in a scratch directory. The second allows the planner to choose its cross color and first pair. The third uses an inferred human pair preference after a shortest cross.

```sh
python pattern_witness/search_witness.py --cache /tmp/xcross-five --solve "R U2 F2"
python goal_choice/evaluate_choices.py --solve "R U2 F2" --method tree_typed_graph
python intent_graph/solve.py --scramble "R U2 F2"
```

## Earlier results and how to reproduce them

The new move predictor retrieves similar decisions from 283,146 human training actions using the **Corner–Edge Pair Graph Neural Network**. On 108,566 held-out actions it reached **76.01%** versus the previous best of **75.32%**. On 66,671 directly recorded face turns from unfamiliar positions it reached **75.07%**, versus **70.29%** for history-matched boosted trees. The separately trained five-board graph reached 75.29% in a validation-selected mixture. Physical and rewired versions each performed 3,324 optimizer updates on the local Apple M1 Pro GPU. The two fixed-frame graph fits each performed another 2,799 GPU updates.

**For practice, request three complete plans with different openings.** The opening model predicts the cross color and first face turn together, then returns certified solutions. On 240 recorded human starts, at least one of its three plans matched both choices 53.75% of the time. The exact-distance model reached 45.00%, and boosted trees reached 48.75%. The opening benchmark is concentrated among 34 speedcubers.

```sh
python joint_opening/joint.py --solve "L2 D' B' U' R' F2 B' R D2 F U2 F2 R2 D L2 D' B" --k 3
```

| Experiment | Files and commands |
|---|---|
| Similar human positions and move retrieval | [Graph memory](graph_memory/README.md) |
| GPU training, physical piece tracks and shuffled links | [Five-board graph](piece_tracks/README.md) |
| History-matched classical competitor | [Five-board boosted trees](history_tree/README.md) |
| Predicting the first turn and cross color together | [Opening-choice planner](joint_opening/README.md) |
| Scoring complete paths in the scramble’s original frame and verifying GPU-trained policies in search | [Full-plan ranking](plan_ranking/README.md) |

Earlier experimental rounds compare [ten-action prediction](temporal_policy/README.md), [dynamic color partners](partner_graph/README.md), [candidate move simulation](action_effect/README.md), [legal stage search](temporal_planner/README.md) and [first-turn-only planning](opening_experiment/README.md). The results and instructions below describe these earlier models.

## Try a full solve

Use Python 3.10 or newer and Node.js 18 or newer. From this directory run the following commands. The graph policy and candidate generator are included locally.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r solver/requirements.txt
python search_extension/solve.py "L2 D' B' U' R' F2 B' R D2 F U2 F2 R2 D L2 D' B" --short-cross
```

Hold white up and green front. For this official scramble the planner prints eight instructions containing 62 face turns, ending in orientation case 44 and T-perm. Add `--json` for both the displayed instructions and original-frame moves. The [saved example](cross_search/example_plan.json) records the complete trajectory.

## Read the experiment

| Evidence | Where to find it |
|---|---|
| Source credits, split identities, tensor format, and independent full-trajectory replay | [Data and loader](data/README.md) |
| Five neural architectures, move-history and boosted-tree controls, data-size study, physical-edge ablations, explanations | [Model experiments](model/README.md) and [held-out metrics](model/model_comparison.tsv) |
| Legal stage generation, search settings selected on development scrambles, and classical solver baselines | [Solver and reproduction commands](solver/README.md) |
| Independent human-style evaluator, held-out world competition starts, matched human comparisons and uncertainty | [Assessment](assessment/README.md), [per-scramble measurements](assessment/results/per_solve.csv), and [paired intervals](assessment/results/paired_intervals.json) |
| Rubric examples of graph construction, prediction, human-readable guidance and independent replay | [Executed PyTorch Geometric tutorial](tutorial.ipynb) and [report source](report/report.md) |

There are 10,089 replay-verified human solutions from 418 people and 6,500 generated solutions, giving 1,067,621 labeled states. The held-out policy test uses 108,566 actions from 65 different people. A further 48 people supply the independent style evaluator. The 240 official benchmark starts come from 240 competitions and are distinct from the training starts under all 24 proper cube rotations.

In the original piece-graph study, the best next-move predictor was the validation-weighted mean of two independently trained piece networks. It achieved **75.14%** top-one accuracy on 108,566 test actions, versus 56.45% for the original longer-trained sticker network and **71.79%** for boosted trees using the same piece information. The 3.35-point gain over these trees has an athlete-bootstrap 95% interval of 2.82–3.57 points. Longer training of the first network alone retained the original checkpoint under validation log loss. [Model trials and commands](model/CUBIE_EXPERIMENT.md)

On the same 240 competition scrambles, retaining correct pair connections improved the single network's ordinary beam compared with a degree-matched rewiring. Adding exact short cross proposals raised style and reduced the number of moves. The combined single graph and frequency-prior planner averaged 62.79 turns, solved all 240, and returned eight or fewer instructions. Separate classical and graph comparisons use the same legal proposals. The full-plan score and direct imitation results answer different questions. These repeated comparisons are exploratory. [Original 240 results](extension_benchmark/original/README.md) · [Exact cross search](cross_search/README.md) · [Alternative ranking rules](search_extension/README.md)

Direct comparisons use 103 real solutions for 42 identical starting positions from 12 cubers. With short cross proposals, opening-turn coverage rose from 54.0% to 94.8%, while the basic piece planner selected the recorded move 15.1% of the time. Human-to-human first-turn agreement was 40.4%. Actual memorization and timed execution remain unmeasured. [Human agreement and candidate coverage](human_agreement/README.md)

## Reproduce locally

Install `requirements.txt` for the full experiment toolchain. The default solve above needs only the smaller solver requirements and Node. The notebook runs against the prepared data and trained models. To check recorded paths, load a PyTorch Geometric graph, refit the models, or rebuild the source archive, follow the component guides above. Run these commands from the project directory to independently score all saved plans and rebuild the publication. Rendering uses Pandoc 3 and pdfLaTeX.

```sh
python -m pip install -r requirements.txt
python solver/verify_outputs.py solver/results/wca_history_guided.jsonl
python assessment/analyze.py .
python extension_benchmark/score.py --original
python cross_search/score.py
python report/figures.py
python report/render.py
```

Source credits remain attached to the human reconstructions. The data guide identifies the pinned Cubalyze snapshot, reco.nz and CubeRoot origins, and World Cube Association export. The solver directory includes licenses for third-party generators and last-layer case definitions. Regenerating the DeepCubeA search additionally requires the official external weights. Its recorded candidates and the frozen evaluator are included for offline scoring.
