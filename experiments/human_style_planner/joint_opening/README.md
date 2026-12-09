# Predicting the cross color and opening turn together

Given a 3×3 scramble in the white-up, green-front frame, the model assigns probabilities to 108 openings. Each opening specifies both the cross color and the first physical face turn. A single white cross, for example, can start with many different turns. A practice cuber can request one plan, or the three highest-ranked distinct openings and choose the one they prefer. Every choice contains all turns through the solved cube, including stage instructions and the original-frame sequence.

From the human_style_planner directory, run the following commands using the project dependencies. The included weights and piece checkpoints suffice for a new solve.

```sh
python joint_opening/joint.py --solve "B2 D2 U' R2 U F2 R2 L B' U' R' D2 R2 F U' R D2 U2" --k 3
python joint_opening/joint.py --solve "R U F2 B2" --k 1 --json
python joint_opening/joint.py
python joint_opening/audit.py
python joint_opening/check_cli.py
python joint_opening/cold.py
```

The final four commands refit the models, regenerate candidates, compute comparisons with the previous turn-only predictor, test live solutions against the archived output, and measure cold latency. The option `--method` accepts `graph`, `rewired`, `trees`, and `distance`. The `--out` argument overrides the results directory for loading and writing.

## Model and data

For each possible first turn, a four-edge pattern database gives the exact remaining moves to each of the six possible crosses. The exact-distance conditional logistic baseline uses these 108 distances, their changes from before the move, face and turn indicators, relations between move and cross faces, and the improvement for alternative colors. These hand-designed features let a model learn color preferences and how willing people are to spend extra turns building a particular cross.

The graph additionally evaluates its frozen next-action policy on the current board and on the board after each of nine possible initial grip rotations. In each rotated view, the turn probabilities are weighted by the probability of the grip rotation and remapped to the initial frame. Conditional on a physical turn, six features give the fraction of that probability mass for which the proposed cross color is held on each of the six faces. The logistic model fits weights for these features. The same calculation, with the same candidate moves, grip-fusion features and optimizer, uses either a boosted-tree policy on oriented pieces or a degree-matched rewired piece network in the controls. Sequences with two or more consecutive initial grip rotations are omitted by this approximation.

The training set has 4,479 recorded starts with face-turn scrambles, including 4,325 directly annotated unique cross endpoints. The 1,453 validation starts supply 1,415 joint labels. We sum joint log likelihood where the recorded cross is known; for the remaining solves, we sum over the six possible colors and supervise the recorded physical first turn. The trained weights come from the original training athletes, with a ridge penalty selected from three values by joint log loss on validation. Labels are defined by the final state of the explicitly annotated cross. All four edges and side stickers must match, and exactly one cross must satisfy the test. Human turns are in the initial frame after converting grip changes and combining adjacent same-face turns. Move and cross labels are never inputs at inference.

The direct test contains 1,764 starts from 65 unseen athletes, of which 1,676 have a directly identifiable cross. The pipeline checks that none of their athlete identities or rotation-equivalent starting states occur in training or validation. No previous solve or preference from a test athlete is available to the model. The direct results give per-solve accuracy, with intervals computed from 5,000 paired athlete bootstrap replicates. These experiments reuse project test cohorts and one set of pretrained weights.

## Measured direct predictions

| Predictor | Physical first turn, 1,764 starts | Cross and first turn, 1,676 starts | Correct joint opening in best three |
|---|---:|---:|---:|
| Joint exact distances | 29.93% | 26.01% | 44.51% |
| Joint distances and boosted trees | 28.29% | 24.82% | 44.75% |
| Joint distances and rewired graph | 31.63% | 27.15% | 48.69% |
| Joint distances and physical graph | 31.58% | 27.03% | 48.09% |

The physical graph’s first-turn forecast sums over cross colors. Its gain over the earlier graph trained to rank only the first turn was **2.72 percentage points** (paired 95% athlete interval 0.90–3.93). Against joint exact distances the gain was **1.64 points** (0.21–5.07). Against the joint tree model it was **3.29 points** (1.74–5.32). On joint top-three coverage the physical graph gained 3.58 points over exact distances (95% interval 2.25–4.72) and 3.34 points over trees (1.32–5.49). True and rewired graph predictions were close. The first-turn result supports learning a cuber’s related opening choices together. The top-three outcome measures coverage with three predictions and does not establish that the first plan is better.

## Choosing complete solutions

The original exact-cross and stage solver offers one complete solution per available opening/color pair. Candidate generation, the shortest legal continuation for each stage, the cap of three returned plans, and tie-breaking are shared by all rankers. Each candidate is independently replayed and checked against its displayed instruction sequence. Rankers score exactly the available pairs with their joint probability, deduplicate pairs, and return up to three alternatives. In general the marginally likeliest first turn and the first turn of the likeliest joint opening can differ.

On the earlier 42-start multi-person panel, 39 starts had a known cross color from at least one recorded person, totaling 94 joint labels. We preserved equal weight per start, including the three starts with one available joint label. On those same starts the physical graph's first complete plan matched both choices 28.97% of the time. Within its three complete plans the match rose to 45.90%. The top-three figures were 39.40% for distances, 36.07% for trees and 44.79% for the rewired graph.

A second set includes 240 test starts beyond the multi-person panel. A stable hash orders labeled solves; the first recording of each rotation-equivalent starting state is retained. This improves the sample size for measuring legal complete-plan coverage. The same athlete can supply several starts. In addition to the by-start intervals in `results/summary.json`, `results/additional_athlete_intervals.json` resamples athletes on this set. Correctness means an exact first-turn and cross-color match to a recorded opening. A person may reasonably choose another opening, and later moves are shared classical continuations. Individual data, all selected full plans, and the learned coefficients accompany the summaries.


| Complete plan selected on 240 additional human starts | Both human choices in the first plan | Both choices in the best three plans |
|---|---:|---:|
| Exact cross distances | 24.17% | 45.00% |
| Distances and boosted trees | 25.00% | 48.75% |
| Distances and rewired graph | 27.08% | 52.92% |
| Distances and physical graph | 28.33% | 53.75% |

All models ranked the same 7,616 replay-verified full candidates on these 240 starts. At least one candidate contained the recorded opening on 77.92% of starts. With three plans, the graph recovered 129 recorded openings, versus 108 for distances and 117 for the tree model. The paired improvement over distances was **8.75 percentage points** (95% athlete-bootstrap interval 3.08–12.78). The gain over trees was **5.00 points** (1.14–8.53). With one returned plan, the graph led distances by **4.17 points** (0.91–9.64) and trees by **3.33 points** (1.06–10.13). The matched graph-versus-rewired top-three difference was 0.83 points (−3.72 to +3.49). The previous multi-person panel contributed another 1,303 verified candidates.

**Athlete representation.** One of 34 cubers supplied 129 of the 240 additional starts. Removing that person left 111 starts. Top-three coverage then reached 58.56% for the physical graph, 50.45% for distances (+8.11 points, interval 1.09–14.73) and 54.05% for trees (+4.50 points, interval 0.00–10.62). If each athlete instead gets equal overall weight, the graph reaches 54.69% versus 50.49% for distances and 50.04% for trees. Uncertainty for that equal-athlete comparison is wide and includes zero. The main results estimate performance on recorded scrambles in this cohort.

Six live command checks returned the same 18 full plans and displayed instructions as the archive. Each new process generated three solutions in 2.60–3.36 seconds on the local laptop during the experiment.

On 12 evenly spaced official competition scrambles, generating three distinct plans in a fresh process took a median of **2.35 seconds**, a 95th percentile of **2.42 seconds** and a maximum of **2.45 seconds**. All 36 plans passed independent replay and used at most 8 instructions. 12/12 requests met the 15-second target and 0/12 met the two-second target.
