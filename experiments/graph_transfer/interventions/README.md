# Does a 3D-trained GNN transfer the way cubies are connected?

We froze a grid GNN trained on 16,384 ordinary 3D positions. At inference, each possible move in a 4D or 5D puzzle is seen as parallel 3×3 cubie grids. We changed only the adjacency matrix inside message passing. The nine cubie features, active-axis coordinates, transformations, pooling, learned weights and search budget were identical. End-to-end success means that, given only the scrambled state, the solver returned legal moves that restored every sticker.

The grid passes messages from physically adjacent cubies. The **rewired** graph reassigns cubies within degree classes. The arrangement is still a connected grid, with the same degree and weight distribution at every cubie and exactly six of the twelve genuine undirected edges. **Self only** supplies each cubie’s own embedding to the learned neighbor branch. The experiment asks whether the frozen 3D weights rely on where their messages come from once applied to the hypercube. The grid itself is prescribed. Its message transformations were learned.

## Complete solves on held-out positions

Each cell gives the percentage solved, averaged over three 3D training seeds using the same 128 six-turn starts per dimension. The search retains four states and stops at eight moves. All axes must be displaced and there is no lookup finish. The intervals resample whole positions while keeping the three seed results together.

| Puzzle | Grid | Rewired | Self only | Grid minus rewired, 95% paired interval | Grid minus self, 95% paired interval |
|---|---:|---:|---:|---:|---:|
| 3D | 57.8% | 52.3% | 27.3% | +5.5 pp [+2.6, +8.6] | +30.5 pp [+23.7, +37.5] |
| 4D | 51.0% | 46.4% | 44.3% | +4.7 pp [+2.1, +7.6] | +6.8 pp [+1.8, +12.0] |
| 5D | 45.3% | 43.8% | 51.6% | +1.6 pp [−1.0, +4.2] | −6.3 pp [−12.5, −0.3] |

The frozen model used genuine neighborhood structure to solve more whole 3D and 4D cubes. The 5D result is different. The grid and rewired layouts were close, while self-only messages gave the highest success rate on average. The estimates concern these fixed checkpoints, the sampled shallow starts and the specified beam. Comparison against retrained matched controls addresses what the architecture could relearn under different neighborhoods. [Replayed paths and per-seed paired counts](results/summary.json) · [Training and topology controls](../controls/README.md)

**An entire 4D solve.** Starting from solved, apply `BAc aCD bCd ABD bCD CAB`. The seed-one 3D checkpoint used the true grid to find `CAb aCd bCd ABd bCD BAC`. That sequence restores every one of the 216 stickers. The returned moves differ in order from directly reversing the scramble. The same checkpoint with the rewired layout or self messages exhausted the budget on this case. This is an illustrative success selected after evaluation. Every method’s full path or budget failure is recorded. [All 4D cases](results/4d.jsonl)

## Sensitivity to the choice of rewiring

Relabeling the grid within degree classes produces 72 distinct assignments of grid edges to cubies. Exactly eight retain six of the twelve genuine edges. In a follow-up we ran every one of these eight layouts on every start and each of the three checkpoints. The control success rate below is the average over the full eight-layout set. The paired bootstrap keeps all layouts and checkpoints for each endpoint together.

| Puzzle | True grid | Mean of eight rewired grids | Grid advantage, 95% paired interval |
|---|---:|---:|---:|
| 3D | 57.8% | 51.8% | +6.0 pp [+3.3, +9.2] |
| 4D | 51.0% | 46.8% | +4.2 pp [+2.0, +6.5] |
| 5D | 45.3% | 43.9% | +1.4 pp [−0.8, +3.6] |

The 4D result persists across the complete matched family when averaged over source seeds. The individual 4D advantages were 0.8, 2.5 and 9.3 percentage points. The 5D evidence leaves a small positive, zero or small negative neighborhood advantage plausible. Across the primary and follow-up studies, independent replay verified all 5,444 complete solutions among 11,520 model/puzzle runs. [All seeds, layouts and interval estimates](results/robustness.json) · [Follow-up design](robustness.md)

## Reproduce

Use the shipped sibling dimension_transfer study, its three source checkpoints and the repository’s pinned cubetransfer.zip. Starting in this directory, the following commands regenerate and replay all outputs. For a different directory layout, pass `--study` and optionally `--archive`. The three runs with `--rewires` in each iteration regenerate the full-layout sensitivity check.

```sh
python source_cases.py
python run.py --dimension 3 --cases results/source_cases.jsonl
python run.py --dimension 4
python run.py --dimension 5
python summarize.py
for seed in 0 1 2; do
  python run.py --dimension 3 --cases results/source_cases.jsonl --rewires --rewire-seed "$seed"
  python run.py --dimension 4 --rewires --rewire-seed "$seed"
  python run.py --dimension 5 --rewires --rewire-seed "$seed"
done
python robustness.py
```

The independent replay reads the original scramble and all returned words back from disk, decodes them and checks them with forward sticker permutations. The beam uses inverse gather permutations. Whole solutions and failures are saved for every condition, as are the checkpoint and case hashes. The source reference excludes reconstructed 3D training, validation and original main-test positions. [Predeclared comparison](protocol.md) · [3D records](results/3d.jsonl) · [5D records](results/5d.jsonl)
