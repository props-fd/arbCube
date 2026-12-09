# Does learning on a three-dimensional cube help solve a four-dimensional one?

**CS224W · Preliminary project report · Type 1**  
arbCube team · pmn, ben-mcaulay, props-fd

## Abstract

Can practice on a three-dimensional cube help a solver learn the four-dimensional version? We compared the **Three-Dimensional Pretrained and Fine-Tuned Graph Neural Network** with the **Four-Dimensional Trained-from-Scratch Graph Neural Network** on cubes with two, three, four, and five pieces along each side. The first model learned from a human-designed solving method and from practice on three-dimensional cubes. Both then trained on the same four-dimensional puzzles. In our larger experiment, we drew one move from each of 100,000 three-dimensional solutions and trained each model on 131,072 four-dimensional puzzles per size. Across 1,536 fresh test puzzles, the pretrained model fully solved 68.6% and the model trained from scratch solved 63.3%, averaged over three training runs. The advantage grew from 1.7 percentage points at side two to 9.0 at side five. A smaller experiment with only 32 training puzzles per size gave a different result after prolonged training. Data scale matters when judging whether pretraining helps.

![Training paths compared on the same four-dimensional puzzles](figures/training-design.png)

*Figure 1. For each side length, the top path starts with examples from a human-designed solving method. The bottom path starts with random weights. Both paths then learn from exactly the same four-dimensional puzzles and face the same test.*

**What counts as solved?** The solver receives the scrambled sticker colors. Only a complete move sequence that restores every sticker to its original face color passes replay. Any valid solution within the common search budget earns credit.

**Why test this?** The initial arbCube report studied imitation of a human-designed method on the ordinary cube and transfer from simulated scrambles in separate experiments. Here the two meet in one test. Our hypothesis was that a model which already recognizes useful changes between neighboring stickers should need less practice when a fourth dimension adds new turns.

<!-- page -->

## Where the training examples come from

The archive contains **110,000 distinct 3 × 3 × 3 starts and 6,783,187 demonstrated face turns**. PyCuber generated the solutions using the human-designed method Cross, First Two Layers, Orientation of the Last Layer, and Permutation of the Last Layer. The two file formats store the same move sequences. Counting each half turn as two quarter-turns gives 7,845,654 potential move labels. The archive supplies three-dimensional demonstrations. We generate four-dimensional examples in the simulator. [Corpus inventory](scaled/corpus-inventory.json) · [Dataset generation code](https://github.com/antbob/qub3rt)

Only the side-three cube has recorded demonstrations. For sides two, four and five, we replayed the same outer-face words backward from solved on the corresponding **three-dimensional** cube, then used the original forward turn as the label at the same three positions. These legal examples capture how outer turns act at different sizes. A side-two puzzle has no edge or center pieces. On sides four and five, a 3 × 3 × 3 demonstration cannot teach a model how to solve independently scrambled inner slices.

**The low-data experiment.** The first comparison deliberately limited the training set to measure the early advantage. The larger-data test on page 4 covers a different training regime. The three-dimensional source and four-dimensional target always have the same side length.

1. The pretrained model learns from three decisions in each of 512 original solutions (1,536 decisions). It then practices on 2,048 scrambles of the same three-dimensional size, mixed with 512 of the original decisions. Those scrambles can turn any layer.
2. Copy all trained weights to the four-dimensional model of the same side. The scratch model starts from the same random initialization the pretrained model had before its first source example. Give both models **32, 256, or 1,024** four-dimensional training puzzles. The smaller sets are prefixes of the larger set. Both update every weight for 20 epochs with the same optimizer, rate, batches and shuffle order. Repeat for three paired random seeds.
3. For simulated training puzzles, an accepted move undoes the final turn of the generating walk. We also accept an earlier inverse when its turn commutes with every later turn. The loss rewards the total probability of the accepted moves. Full-solve evaluation accepts any legal path to the goal.

| Side length | Three-dimensional stickers | Four-dimensional stickers | Four-dimensional legal turns |
|---:|---:|---:|---:|
| 2 | 24 | 64 | 48 |
| 3 | 54 | 216 | 72 |
| 4 | 96 | 512 | 96 |
| 5 | 150 | 1,000 | 120 |

*Table 1. One turn selects an axis, any one layer, a perpendicular coordinate plane and a quarter-turn direction. The fixed-frame convention includes inner and central layers. In four dimensions this gives 24 legal turns per unit of side length. The solved test checks colors at fixed sticker positions.*

<!-- page -->

## How one graph model can play all eight puzzles

Consider two neighboring stickers of the same color. If a proposed turn sends just one away, that contact might break. If the turn instead brings another sticker of the correct color into place, it might repair a face. Both events occur in three and four dimensions. The model learns how much weight to give these local changes when ranking turns.

A node is a sticker position. Two nodes share an edge if they are one lattice step apart on the same face. The first pass asks whether at least half a sticker’s neighbors share its color. For each proposed turn, the second pass compares pairs that cross the boundary of the moving layer. It records whether the stationary and moving stickers match the face before and after the turn, and whether the stationary sticker has support from its neighbors. A second summary describes the moving stickers’ changes relative to their own goals.

The model averages each group of messages. It always produces 50 contact frequencies and nine single-sticker frequencies per turn. A shared 24-unit nonlinear layer scores each legal turn using these 59 numbers. There are **1,464 trainable parameters** for every size and dimension. Graph edges and message categories come from geometry. The fitted weights learn how to value them. The experiment changes only the weights at the start of four-dimensional training.

**Two excerpts from the PyTorch Geometric implementation.** First, each edge reports whether its endpoints agree. A sum at the receiving node yields both the number of agreements and its degree.

```python
def message(self, color_i, color_j):
    agrees = (color_i == color_j).long()
    return torch.cat((agrees, torch.ones_like(agrees)), dim=1)
```

Next, one-hot messages are averaged across the contacts affected by a turn. A face that has twice as many contacts can still have the same proportion of repaired contacts.

```python
def mean_histogram(classes, width):
    votes = F.one_hot(classes, num_classes=width).float()
    groups = torch.zeros(len(classes), dtype=torch.long)
    return global_mean_pool(votes, groups, size=1)[0]
```

The optimized code and the PyTorch Geometric reference agreed to within 0.0000020 on turn scores for the 12 source and 96 target checkpoints in the low-data study, testing every action on four states per puzzle geometry. [Executable graph implementation](verify_graph.py) · [Trained action scorer](models/scorer.py)

**Relation to prior work.** Agostinelli and colleagues showed that learning from states generated backward from the goal can guide search on an ordinary cube. Yehudai and colleagues explain why a model that accepts graphs of any size can still fail to generalize when local structure changes. Our experiment connects these questions by measuring the value of three-dimensional pretraining after both models receive the same four-dimensional supervision. [Agostinelli et al., 2019](https://www.nature.com/articles/s42256-019-0070-z) · [Yehudai et al., 2021](https://proceedings.mlr.press/v139/yehudai21a.html)

<!-- page -->

## What happens with 131,072 training puzzles per size?

**Source training.** We expanded from 512 to 100,000 complete three-dimensional trajectories and verified all 100,000 recorded native starting states. We sampled one decision per trajectory so the training budget covered different solves. Late positions can coincide even when starting scrambles differ. This yielded 64,883 distinct sampled states at side two and 77,766 at each larger side. We then mixed 16,384 simulated three-dimensional scrambles per side with 4,096 of the demonstration decisions. These source models begin a separate experiment. [Source training](scaled/SOURCE.md)

**Four-dimensional training.** We generated 131,072 distinct target puzzles for each side length (524,288 total). The first 32,768 examples form a common prefix. The first schedule makes 512 updates. The two longer schedules make exactly 2,048 updates with batches of 64. One repeats the prefix four times; the other sees each of the 131,072 puzzles once. Each pair uses the same data order, optimizer, three seeds and search budget. We locked 1,536 fresh test puzzles before fitting, 128 per side and scramble length (4, 6, and 10 turns). [Training design](scaled/target-protocol.md) · [Test design](scaled/eval-protocol.md)

| Target puzzles per side × passes | Pretrained | Scratch | Gain in points (95% interval) |
|---|---:|---:|---:|
| 32,768 × 1 | 65.0% | 60.9% | +4.1 [3.0, 5.2] |
| 32,768 × 4 | 69.1% | 63.3% | +5.8 [4.6, 7.1] |
| 131,072 × 1 | 68.6% | 63.3% | +5.3 [4.1, 6.5] |

*Table 2. Full solves averaged over the three paired training seeds. Each row has 1,536 distinct puzzles and 4,608 attempts per method. Test puzzles are shared across rows. Intervals resample whole test puzzles.*

![Effect of three-dimensional pretraining by puzzle size in the larger study](figures/scale-transfer.png)

*Figure 2. Positive differences favor pretraining. Each interval resamples full puzzles within size and scramble length, keeping each puzzle’s three seed pairs together. The two longer schedules have equal target training budgets measured in updates.*

At 131,072 target puzzles, pretraining improved full solves by **1.7, 4.2, 6.3 and 9.0 points** for sides two through five. The gain was **7.7 points** on ten-turn scrambles (27.9% versus 20.2%). At fixed updates, switching from repeated to fresh examples changed the overall pretraining gain by −0.48 points (95% interval −1.00 to +0.07). Both large-data schedules favored pretraining. [Counts, intervals and full solutions](scaled/README.md)

<!-- page -->

## Complete solutions in the low-data experiment

For each side we tested 64 new endpoints from each of three scramble lengths (4, 6 and 10). A separate 288-puzzle pilot selected the same lengths for all sizes using the two models’ pooled success rate. Each test state displaced sticker colors from all four axes. Training, diagnostic, pilot and final endpoints were checked for overlap within each target size. The 768 final puzzles were each tested with three paired seeds. The resulting 2,304 model–puzzle trials per method and budget reuse those same 768 puzzles.

Each search kept the three highest-ranked distinct continuations, could look up an exact finish within two turns, and could return at most two turns more than the generating length. The solver received the scrambled state and this cap. Only the evaluator saw the generating sequence. Search width and path budget were identical across models. The metric is a full solve within that budget; shortest paths and runtime are separate questions.

![Paired solve rates across side lengths and target training budgets](figures/solve-rates.png)

*Figure 3. Each panel follows one side length. Each point is the proportion of complete solutions on that size’s held-out puzzles, averaged over the same three training seeds. The vertical gap measures the benefit of changing the initialization at a fixed four-dimensional data budget.*

| Four-dimensional examples per size | Pretrained, then fine-tuned | Trained from scratch | Paired gain in percentage points (95% interval) |
|---:|---:|---:|---:|
| 32 | 62.8% | 52.2% | +10.6 [8.2, 13.1] |
| 256 | 62.1% | 57.4% | +4.7 [2.6, 6.9] |
| 1,024 | 64.0% | 63.0% | +1.0 [−0.3, 2.4] |

*Table 3. The low-data 95% intervals resample whole test puzzles within each size and length, retaining their three paired seeds. At 32 examples, all three seeds favored pretraining. Resampling seed pairs as well gave a similar interval of +7.9 to +13.3 points. The uncertainty describes the sampled scrambles and training procedure.* [Complete outcomes](solve/results/summary.json)

<!-- page -->

## Does the head start survive longer training?

The 20-epoch schedule gives both models 20 updates with 32 examples, 80 updates with 256 examples, and 320 updates with 1,024 examples. The paired comparison within each budget is fair, but the change between budgets combines two effects. The models see additional examples **and** take additional training steps. An exploratory follow-up held the 32 examples fixed and gave both models 320 updates. It reused the same initializations and the same 768 test puzzles. The original 20-step checkpoints were reproduced exactly before running the longer fits.

![Gains under the two target training lengths using the same 32 examples](figures/training-steps.png)

*Figure 4. Each dot or square is the percentage-point difference in full-solve rate after training on the same 32 examples per size. The bars show pointwise 95% paired intervals over held-out puzzles. Values to the right of zero favor pretraining. All four sizes favored pretraining at 20 updates; none showed a clear positive gain at 320.*

Under longer training, the pretrained model fell from **62.8% to 51.3%**, while scratch rose from **52.2% to 53.6%**. The overall advantage changed from **+10.6 to −2.4 percentage points**. The paired change was −13.0 points (95% interval −15.9 to −10.2). Thus, the reversal came mostly from the pretrained model losing ground. Prolonged fitting on 32 examples may have overfit the training set or weakened useful transferred weights. The experiment measures the change in test performance and cannot distinguish these explanations. [All paired outcomes and intervals](solve/results/exposure_summary.json) · [Complete solution sequences](solve/additional-update-solutions.zip)

At 1,024 examples and the same 320 updates, both models performed better than when reusing 32 examples for 320 updates. Under the training schedules tested, pretraining provides a useful early starting point. This small-source experiment gave little evidence of a lasting average advantage. The separately tested larger-source models retained a gain after 2,048 updates.

<!-- page -->

## What changes with puzzle size and difficulty?

**Side length.** At 32 examples, pretraining improved the solve rate by **10.4, 6.3, 20.3 and 5.6 percentage points** at sides two through five. The largest gain came on side four, at 64.9% versus 44.6%. There was no steady rise with side length. At 1,024 examples the differences were +0.2, −2.1, +2.3 and +3.8 points. Side three favored scratch and side five still favored transfer. These per-size comparisons are exploratory, with pointwise intervals. [Per-size rates and intervals](solve/results/summary.json)

**Scramble difficulty.** With 32 examples, the largest gain came on six-turn scrambles, where 73.0% solved after pretraining versus 53.0% from scratch. On four-turn scrambles both were already above 91%. On ten-turn scrambles the rates were 20.7% and 11.7%. This documents what the solver can do over complete paths while showing how strongly the result depends on puzzle difficulty.

**Inside the move predictions.** A separate test used 256 new target states per size and checked whether the top-ranked move was a known way to undo one scramble step. At 32 examples, on states where only inner-layer undo moves were labeled, pretraining lifted this accuracy by 15.3 points on side four (96 states) and 7.2 points on side five (120 states). Those states exercise turns absent from the outer-face demonstrations but present in the three-dimensional practice phase. [Move-level results](models/results/move_accuracy.csv)

**One complete side-five solution.** Six-turn test case 2 used inner and outer layers. The pretrained model with 32 target examples and seed 11 restored all 1,000 stickers. For example, `B+2/AC+` selects layer +2 on axis B and turns it through a positive quarter-turn in the A–C plane.

| | Turns in order |
|---|---|
| Scramble | `B+2/AC+ A+0/BC+ B-4/CD+ C+4/BD- C+2/AD- C-4/AB-` |
| Solution | `C-4/AB+ C+2/AD+ C+4/BD+ B-4/CD- A+0/BC- B+2/AC-` |

**Scope of the finding.** The initialization includes demonstrations and simulated three-dimensional practice. Their individual contributions cannot be separated by this two-model comparison. The larger study also changed source coverage, target coverage and the test sample together. Estimates within each matched schedule isolate the effect of the pretrained starting weights. Differences between the two studies cannot be assigned to one change. The target data and optimization are matched within each pair. The pretrained model spends additional computation on the source puzzle. Conclusions apply to the selected scramble lengths, four side lengths and three training seeds. Longer walks and uniformly sampled reachable configurations could give different results.

[Reproduction guide and complete search outputs](README.md)
