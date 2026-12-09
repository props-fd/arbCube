# Full-puzzle evaluation at the larger data scale

The locked test cohort has 1,536 fresh four-dimensional sticker states. For each side length two through five, 128 endpoints come from each of four-, six- and ten-turn random walks. The three lengths and the width-three beam were fixed from the previous study. The new test scrambles were generated before inspecting any expanded-data model results. They use seed 98710451 with side length and generating length as separate random number seed components. Within each walk a legal single-slice quarter-turn is sampled uniformly, except for the immediate inverse of the prior turn. We retain distinct endpoints outside the radius-two goal table, with misplaced sticker colors on all four axes. Hash checks exclude the previous training, diagnostic, pilot and test sets. The expanded training generator also excludes every new evaluation state.

For each side, both scorers fit the same four-dimensional states. The budgets are 32,768 and 131,072 distinct training states; the first set is the prefix of the second. They share the evaluation endpoints, width-three beam, exact two-turn finish, path-length cap of generating length plus two, and three weight-initialization seeds. The primary endpoint is the proportion of complete solves after four epochs at 32,768 states and after one epoch at 131,072. These fits both receive 2,048 updates at batch size 64. Their paired contrast measures the change when additional unique labels replace repeated examples. A one-epoch checkpoint at 32,768 states measures earlier performance. Case files preserve all eighteen outcomes and every turn of each successful solution. A successful word must restore all fixed-frame sticker colors on replay.

Intervals use 10,000 paired bootstrap resamples of entire puzzles within the twelve side-and-length strata, retaining both methods and all three paired seeds together. Each stratum gets equal weight. The sensitivity interval additionally resamples the three seeds as a paired block across every puzzle. The test compares training procedures on this short-scramble distribution. Each generating length is an upper bound on the distance to solved.

Run from the study directory after generating the target checkpoints. Generate the evaluation hashes first so the target-training script can exclude them.

```sh
python scaled/make_solve_cases.py
for n in 2 3 4 5; do
  python scaled/paired_solves.py --size "$n" --arm scratch
  python scaled/paired_solves.py --size "$n" --arm transfer
done
python scaled/paired_solves.py --summarize
```
