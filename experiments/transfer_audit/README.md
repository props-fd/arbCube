# Which moves transfer from a 3³ cube?

This experiment freezes the archived piece-slot GNN trained on one million 3³ random-walk states. It asks whether its success on bigger puzzles survives scrambles that actually move the center stickers between faces. A second transfer direction keeps side length three and changes the dimension to four.

## Method

We drew 700 fresh starts with a fixed seed. Each cell contains distinct, nonsolved endpoints of canonical quarter-turn walks. Six endpoints recur in different cells, giving 694 unique positions overall. Depth is the number of turns used to generate a start. Its shortest solution can be shorter. The source-puzzle results measure performance on newly sampled walks from the familiar domain. The original training states are unavailable for comparison with these endpoints.

| Puzzle | Sticker positions | Cubie slots in the GNN | Legal quarter turns | Inner turns |
|---|---:|---:|---:|---:|
| 3³ | 54 | 26 | 12 | 0 |
| 4³ | 96 | 56 | 18 | 12 |
| 5³ | 150 | 98 | 24 | 12 |
| 3⁴ | 216 | 80 | 48 | 0 |

The archived engine fixes a reference frame. On even cubes it omits the negative outer layer on each axis. On odd cubes it omits the central slice. We registered the tuple (5, 3) with the engine to generate the 5³ geometry using its existing rules. A 4D move turns one allowed layer by 90 degrees in a coordinate plane.

At each depth (2, 4, 6), we sampled 40 starts per puzzle and move regime. The 4³ outer-only cell at depth two uses 20 because its six outer generators allow few distinct endpoints. On 4³ and 5³ the outer-only stratum samples exclusively outer moves. The inner stratum samples all canonical moves and conditions on at least one inner turn. Those strata have experimental sampling weights. An average over them would depend on the chosen scramble distribution. Every one of the 240 inner-stratum starts has a single-sticker center cubie showing the wrong face color. Outer turns alone preserve center color on each face, so each of these starts genuinely requires an inner turn to solve in this frame.

Three policies see the same starts, legal moves and search budgets. The trained and randomly initialized GNNs both have 350,084 parameters. The random control uses one initialization. The physical baseline assigns each move one logit unit for each sticker that would show its solved color after that move. All policies use the archived beam search, which ranks paths by the sum of move log-probabilities. Search on inner-stratum and outer-stratum scrambles has access to **all** legal moves. The two fixed budgets use beam 4 with a length cap of scramble depth + 2, and beam 32 with depth + 4. This second budget uses the archived beam width and a per-depth cap. Each returned solution was replayed using both the archive's gather convention and its forward permutations.

## Evidence

At depth six and beam 32, the GNN solved **36/40 outer-only 4³ starts** (90%, 95% Wilson interval 77–96%) and **5/40 inner-slice starts** (13%, 5–26%). The sticker-count policy solved 6/40 in each regime. On the outer-only starts there were 30 wins for the GNN alone and zero for sticker count alone. On the inner-slice starts the respective counts were four and five. A pooled solve fraction would obscure where the policy contributed.

| Depth-six suite, beam 32 | Frozen GNN | Sticker count | Random GNN |
|---|---:|---:|---:|
| 3³ source | 40/40 | 5/40 | 0/40 |
| 4³ outer only | 36/40 | 6/40 | 0/40 |
| 4³ with inner turns | 5/40 | 6/40 | 0/40 |
| 5³ outer only | 28/40 | 8/40 | 0/40 |
| 5³ with inner turns | 7/40 | 9/40 | 0/40 |
| 3⁴ | 30/40 | 5/40 | 0/40 |

Increasing the beam and length cap together raised the GNN's depth-six outer-only 4³ result from 7/40 to 36/40. The inner-slice result rose from 1/40 to 5/40. On 5³ the wider-budget advantage over sticker count was likewise concentrated on outer-only starts. The 3⁴ result shows transfer under a change of dimension with the side length held fixed. All three target results concern these shallow walk distributions.

![Fractions solved at depths four and six by the frozen GNN and physical baseline. Error bars show pointwise 95% Wilson intervals.](results/transfer.png)

The tables retain sample sizes, 95% Wilson intervals for individual solve fractions, solution lengths, and paired outcomes under each budget. Intervals describe variation across sampled starts, conditional on this one source checkpoint. The strength of a transfer result depends on both the move regime and the baseline. [Solve rates, including exact inner-turn counts](results/rates.csv) · [Paired wins and losses](results/paired.csv)

## Prospective test of a center-based switch

We fixed one rule after the exploratory audit. At every frontier state, use sticker-count logits if any single-sticker cubie is on the wrong color facet. Otherwise use the frozen GNN. We recorded this rule, seed, budgets and outcome before running the follow-up. The 320 new endpoints were unique and disjoint from the audit. [Protocol](prospective_protocol.md)

| Width 32, 40 starts per cell | Frozen GNN | Sticker count | Center-based switch |
|---|---:|---:|---:|
| 4³ outer, depth 4 | 40 | 37 | 40 |
| 4³ inner, depth 4 | 28 | 32 | 32 |
| 4³ outer, depth 6 | 39 | 7 | 39 |
| 4³ inner, depth 6 | 7 | 6 | 5 |
| 5³ outer, depth 4 | 40 | 35 | 38 |
| 5³ inner, depth 4 | 31 | 36 | 36 |
| 5³ outer, depth 6 | 25 | 13 | 16 |
| 5³ inner, depth 6 | 9 | 8 | 10 |
| **All 320** | **219** | **174** | **216** |

The switch gained 13.1 percentage points over sticker count (95% paired interval +9.7 to +16.6). Its difference from the frozen GNN was −0.9 points (−5.3 to +3.1). The eight equally weighted cells each contributed 40 paired starts. We used 20,000 stratified bootstrap draws, resampling starts within each cell. Uncertainty is conditional on the frozen checkpoint and reported scramble regime. A cell with zero disagreements has a degenerate bootstrap interval.

On starts generated with inner turns, the switch gained 5.0 points over the frozen GNN (−2.5 to +12.5). On outer-only starts, it lost 6.9 points (−10.6 to −3.1). Most of the cost came from the 5³ outer-only depth-six cell, where nine starts solved by the frozen GNN failed under the switch and none changed in the opposite direction. Initially correct centers can become displaced on a beam branch. Indeed the switch routed 7,478 of the 9,000 frontier states evaluated in that cell to sticker count. The observed association between starting geometry and solver success was insufficient to justify this per-state switch as a general improvement. [Paired outcomes](results/prospective/paired.csv) · [Stratified intervals](results/prospective/summary.json) · [Routing counts](results/prospective/metadata.json)

## Reproduce

From the repository root, run these commands with Python, NumPy, PyTorch and Matplotlib. The recorded environment used NumPy 2.2.6, PyTorch 2.12.0 and Matplotlib 3.10.9. No training or target-puzzle adaptation is required.

```sh
python experiments/transfer_audit/audit.py --budget narrow
python experiments/transfer_audit/audit.py --budget archive_width
python experiments/transfer_audit/summarize.py
python experiments/transfer_audit/audit.py --budget prospective
python experiments/transfer_audit/prospective_summary.py
```

Each results directory contains one JSON-lines record per start with scramble and solution move indices, the number of inner turns, center displacement, and the endpoint hash. Metadata records the archive and model hashes, engine sizes, thread settings, and elapsed CPU-run wall time. [Narrow-beam cases](results/narrow/cases.jsonl) · [Wider-beam cases](results/archive_width/cases.jsonl)
