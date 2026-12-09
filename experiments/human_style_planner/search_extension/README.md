# Scoring each turn in a complete plan

The original solver sums negative log probabilities along a partial solution. Every additional move incurs positive cost even if it fits the human model well. Yet the study’s independent evaluator measures average log probability per face turn. This experiment changes the search objective at **each pruning step** so that candidates reaching the same stage can compete on their average score. The human network still observes the physical cube, recent moves and remaining work. Its weights are frozen.

For a branch with T face turns, A scored actions (including an initial grip rotation when present), movement surprisal L, stage surprisal S, and predicted remaining action count R, the cost is

```
(L + gamma * S) / max(1, A) + compactness * (T + 0.2 * R)
```

The first term is mean surprisal per observed action. The second uses face turns and the original remaining-work head to penalize longer plans. Lower is better. The base normalization uses the original width-three beam, physical completion tests, two candidate variants and case compiler. Its search can spend more moves for higher style likelihood with this loss.

## Frozen development choices

The procedure and four grid cells are recorded in [protocol.json](protocol.json). Only the 24 original development scrambles selected the settings. The independent evaluator was used to compare the **completed development paths**. It supplies no scores during search. Both the graph and boosted trees selected a compactness cost of 0.005 and a stage weight of zero from identical grids. The self-message control inherited those choices. Per-start outputs and the complete development table are shipped in this directory. [Frozen settings](frozen.json)

From the project root, the following commands regenerate the development experiment and apply the frozen choice to an arbitrary JSONL scramble manifest. Each record needs an id and integer `scramble_moves` in the solver’s URFDLB convention.

```sh
python search_extension/mean_search.py --develop --model graph --out search_extension/development_graph.jsonl
python search_extension/mean_search.py --develop --model tree --out search_extension/development_tree.jsonl
python search_extension/freeze.py
python search_extension/mean_search.py --manifest data/wca_benchmark.jsonl --model graph --out search_extension/original/mean_graph.jsonl
python search_extension/mean_search.py --manifest data/wca_benchmark.jsonl --model self --out search_extension/original/mean_self.jsonl
python search_extension/mean_search.py --manifest data/wca_benchmark.jsonl --model tree --out search_extension/original/mean_tree.jsonl
```

The additional `--model cubie` and `--model rewired` options apply the frozen graph setting to the cubie-pair policy and its degree-matched rewired control. These are supplementary interactions between the new representation and the new search objective.

The same physical replay used for the original benchmark checks the returned instructions. `path_redundancy.py` measures adjacent same-face reductions on the original-frame sequence and revisits to the same physical cube state after applying those reductions. A loop can be erased without changing the endpoint. Reductions are diagnostics and can cross named stage boundaries. The supplied human reference consists of 40 different recorded starts, with adjacent moves already collapsed by the reconstruction pipeline. It is useful for contextualizing repeated states, not for measuring human adjacent-pair reductions. The [original benchmark guide](../extension_benchmark/original/README.md) describes both scoring conventions and the paired intervals.

```sh
python search_extension/path_redundancy.py search_extension/original/{mean_cubie,mean_rewired,mean_tree,dual_cubie,dual_tree,dual_rewired,lookahead_cubie,lookahead_tree,fixed_prior}.jsonl assessment/human_benchmark.jsonl --out search_extension/path_redundancy.json
```


## Run a two-frame graph solve

From the project root, `python search_extension/solve.py "R U F2 D L B2"` prints a full cubie-graph plan with the frozen two-frame objective. Use `--json` to retrieve every printed instruction and the original-frame action list.

## Follow-up experiments on the original 240 starts

The original benchmark remains in `data/wca_benchmark.jsonl`. Its complete outputs from this directory are in `original/` and its [per-method results and paired intervals](original_comparison.json) can be rebuilt below. `report_original.py` independently verifies the full solutions and returns paired intervals for the methods. Its `judge` field uses adjacent-turn-reduced sequences for the evaluator, matching how recorded human sequences were presented to it. `emitted_style` uses every literal face turn, matching the 240-start study’s original scoring convention. Both use exactly the same held-out human evaluator. Warm timings depend on CPU contention and count only the solve after loading.

**Pruning one stage later.** The standard beam keeps three prefixes after the cross. `lookahead.py` keeps the best cross for each of the six colors until one pair has been solved, then returns to width three. Both the GNN and tree use the same expansion and ranking budgets. We compared the original and delayed pruning on 24 development starts, selecting the extension if the cubie graph improved. Mean cubie development likelihood increased by 0.002 nats per turn. Proposals rose from 65.2 to 80.5 per solve. The frozen original-scramble measurement determines whether this small development difference generalizes. [Development comparison](lookahead_selection.json)

**Two reference frames for style.** The physical network is trained on the stickers as the cuber views them after changing grip. The human-style evaluator operates on turns in the initial reference frame. Running `orientation_audit.py` checks 108 distinct grip/turn combinations against the full human training permutation implementation, using 54 unique sticker IDs. Every observation and endpoint matched, including the initial whole-cube rotation. This motivated adding a second source of historical information rather than changing the physical geometry.

We fitted a fixed-frame next-turn model to 240,262 canonical face turns from exactly 4,505 training solves. It counts the previous four turns and backs off to shorter histories with five pseudocounts per observed context. The two-frame objective assigns equal weights to average graph or tree move surprisal in the displayed grip and average sequence surprisal in the initial grip. It retains the 0.005 compactness coefficient. This single prespecified blend raised the cubie graph's emitted development score by 0.103 and the boosted trees' by 0.122. The underlying graph, training weights, candidate generator, beam width and independent evaluator are unchanged across this comparison. A pure fixed-frame n-gram independently checks whether the learned physical state features add value once the additional prior is available. A degree-preserving rewired network controls for connecting the correct pieces. [Training inventory](fixed_frame_training.json) · [Development results](dual_selection.json)

```sh
python search_extension/orientation_audit.py
python search_extension/frame_prior.py --fit
python search_extension/frame_prior.py --dev --method cubie
python search_extension/frame_prior.py --dev --method tree
python search_extension/frame_prior.py --select
python search_extension/frame_prior.py --manifest data/wca_benchmark.jsonl --method cubie --out search_extension/original/dual_cubie.jsonl
python search_extension/frame_prior.py --manifest data/wca_benchmark.jsonl --method fixed_prior --out search_extension/original/fixed_prior.jsonl
python search_extension/report_original.py
```

`FixedFramePrior.load()` and `make_frame_rank(prior, policy_weight=.5)` expose the frozen objective to other legal move generators. The resulting `rank, clear` pair supplies the search callback and per-scramble cache reset. Use `policy_weight=0` with `policy=None` to run only the classical prior. For delayed pruning use `lookahead.py --develop --model cubie`, repeat for tree, and run `lookahead.py --select`. Add `--model cubie --manifest data/wca_benchmark.jsonl --out search_extension/original/lookahead_cubie.jsonl` to rerun the chosen graph treatment.


**Results with the original legal candidates.** The two-frame cubie graph averaged −1.597 canonical style units per turn and 66.47 emitted turns, compared with −1.636 and 65.16 for its held-frame score alone. The paired 95% interval for the style improvement excluded zero. Replacing physical pair edges with rewired edges in the two-frame model reduced style by 0.023 (95% interval 0.004–0.042) at essentially identical length. The boosted-tree hybrid scored −1.555 at 68.45 turns, and the pure fixed-frame frequency model scored −1.561 at 69.81 turns. Across 240 starts, every method produced a complete plan in eight or fewer instructions. Under this generator, graph guidance trades some evaluator score for fewer face turns. The independent evaluator operates in the initial frame, so this score may favor this representation. The tree with all 328 piece-level features received −1.606 for 67.01 turns in this same search. The cubie graph minus this feature-matched tree scored +0.009 (95% interval −0.011 to +0.030). A separate comparison to actual human decisions is in the [human agreement study](../human_agreement/README.md).
