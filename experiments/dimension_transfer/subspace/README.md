# Does a 3D-trained GNN solve genuinely four-axis positions?

At true distance eight, a frozen GNN trained on the ordinary 3×3×3 cube solved **16 of 48 four-axis positions** and **5 of 48 embedded three-axis positions** on the 3×3×3×3 hypercube. Fifteen of those sixteen four-axis solutions were shortest paths. Each policy received the scrambled sticker state and the same 48 legal quarter turns. The sampler alone saw the generating sequence.

**How we distinguish the positions.** An embedded scramble uses the twelve XYZ moves that act identically in each W slice and preserve the two W-colored facets. We verified that restricting these turns to W=0 gives exactly the ordinary 3D cube’s twelve quarter-turn permutations. A coupled endpoint has a sticker from an X facet on a wrong facet, and likewise for Y, Z and W. Any solution confined to three coordinate axes would preserve the home facets of the omitted axis. These four witnesses exclude every choice of three coordinate axes. They certify that every solution to the position requires all four axes. The witnesses and exact-length checks are specified in the [protocol](protocol.md).

**How we match difficulty.** Every scramble is certified to have its stated shortest distance under the full 48-move set. We combine exact enumeration around solved and the candidate endpoint with a permutation-parity argument. The radius-three ball from solved has 1, 48, 1,864 and 70,752 distinct states in its successive layers. We sampled 48 distinct endpoints at each distance per stratum. These are conditional random-walk populations. At the same distance, they can still differ in sticker disorder, the number of optimal paths, and the messages available to the policy.

## Complete solve rates

| Exact quarter turns | Start type | 3D-trained GNN | Sticker agreement | Random GNN |
|---:|---|---:|---:|---:|
| 4 | Embedded XYZ | 46 / 48 | 33 / 48 | 36 / 48 |
| 4 | Certified four-axis | 46 / 48 | 47 / 48 | 43 / 48 |
| 6 | Embedded XYZ | 29 / 48 | 2 / 48 | 5 / 48 |
| 6 | Certified four-axis | 33 / 48 | 10 / 48 | 10 / 48 |
| 8 | Embedded XYZ | 5 / 48 | 0 / 48 | 0 / 48 |
| 8 | Certified four-axis | 16 / 48 | 0 / 48 | 3 / 48 |

![Complete solve rates by exact distance, split by embedded XYZ vs certified four-axis starts. Pointwise 95% Wilson intervals are shown for each policy.](results/solve_rates.png)

**Figure.** The beam retains 16 candidates at each step and allows solutions up to two turns above the optimum. At distance four on coupled inputs, successor sticker agreement solved 47/48. At distance eight on those inputs, the trained policy solved 16/48 while sticker agreement solved none. The GNN’s solve fraction on coupled versus embedded inputs at distance eight differed by 22.9 percentage points, with a pointwise 95% bootstrap interval of 6.3–39.6 points. The interval pertains to these sampled distributions and this fixed checkpoint. Narrowing the beam to four candidates gave 8/48 versus 1/48 at distance eight. [Both budgets, individual intervals and paired policy effects](results/summary.json)

**What the first move reveals.** At distances four and six we exhaustively identified every move that keeps the solution on a shortest path. Distance-six embedded starts averaged 1.17 optimal first moves. Coupled starts averaged 1.46. For sticker agreement, a greedy tie-broken first move was optimal 32.8% of the time on embedded inputs and 43.8% on coupled inputs. For the GNN the corresponding rates were 54.2% and 50.0%. The higher coupled beam solve count therefore coexists with slightly lower first-decision accuracy for the trained model. [Exact action sets and state-level greedy scores](results/decision_audit.json)

## One blind eight-turn solution

The first coupled start at exact distance eight solved by the wider GNN has endpoint SHA-256 `fc45576cb6fa5e330a97e162c6029cfb72658e60ee97905e46f7510c22cb256b`. Each token names a selected facet followed by a signed rotation plane. For example, `Z+[Y>-W]` selects the positive Z layer and rotates positive Y toward negative W by 90 degrees.

| | Quarter turns in replay order |
|---|---|
| Scramble from solved | `Z+[Y>-W] X-[Y>-W] W-[X>+Y] Y-[Z>+W] W-[Y>+Z] Z-[X>+Y] X-[Y>+W] W+[X>+Y]` |
| GNN-guided solution from this state | `W+[X>-Y] X-[Y>-W] Z-[X>-Y] W-[Y>-Z] Y-[Z>-W] W-[X>-Y] X-[Y>+W] Z+[Y>+W]` |

The scrambled negative X facet contains stickers whose home facets are positive X, positive Y, negative Z and positive W. Those four displaced stickers certify the axis requirement. Applying the returned sequence restores every sticker’s home color. All **583 complete returned sequences** from 1,728 trials are stored alongside their generating scrambles, witness coordinates, move IDs and readable steps. Failure rows identify the exhausted search budget. [All per-start records](results/cases.jsonl)

## Reproduce

Use NumPy 2.2.6 and PyTorch 2.12.0 for the recorded CPU run, and Matplotlib for the figure. Starting in this folder, pass the tracked arbCube archive as an absolute path.

```sh
python subspace.py --archive /path/to/arbCube/cubetransfer.zip
python summarize.py
python decision_audit.py --archive /path/to/arbCube/cubetransfer.zip
python replay.py --archive /path/to/arbCube/cubetransfer.zip
python plot.py
```

The replay command verifies every stored solution, the named move sequences, the subspace witnesses and the exact-distance labels without running any beam search. [Archive digest, model digest and sampling rejection counts](results/metadata.json)
