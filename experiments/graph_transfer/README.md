# What graph structure transfers from a cube to a hypercube?

A corner piece has two addresses: the slot it occupies and the slot where it belongs. A graph neural network can send different messages along the link between those addresses and along the links to physically adjacent pieces. Does learning that distinction on an ordinary Rubik’s cube help solve a puzzle with an extra spatial dimension?

**Yes, for the cubie-slot network we tested.** We froze its 3D-trained encoder, discarded its move picker, and fitted a new linear move picker on 1,024 higher-dimensional examples. On a fresh set of 128 five-dimensional scrambles, the two fitted heads solved **80 and 76**. A random encoder with the identical architecture solved **53 and 63**. Breaking the correspondence between the edges and the puzzle reduced the pretrained encoder’s advantage by **12.5 percentage points**. Every success required a move sequence that restored every sticker.

![Geometric neighbors and home-slot links in one cubie graph](interventions/results/relations.png)

*Figure 1. A cubie-slot graph carries both geometric and state-dependent information. A turn can change the home-slot messages while the physical neighborhood stays fixed.*

**The puzzle.** Keep three positions along each axis and increase the number of axes from three to four or five. A move selects an outer layer and rotates it by 90° in one coordinate plane. The 3D, 4D and 5D puzzles have 54, 216 and 810 stickers and 12, 48 and 120 legal moves. The fixed coordinate frame gives an unambiguous solved state. Six-turn random walks give the planner only the endpoint. We retained distinct endpoints with misplaced sticker colors from every axis. Every generating sequence is an upper bound on solution length.

[Complete solution sequences](graph-solution-sequences.zip) · [Run the solvers and experiments](REPRODUCE.md)

<!-- page -->

## Does the pretrained encoder need the right graph?

Each visible cubie slot is a node, giving 26 in 3D, 80 in 4D and 242 in 5D. Four layers update a 128-component vector per node. Each layer has distinct learned transformations for its own vector, immediate geometric neighbors, the home slot of its current piece, and the reverse home relation. The home address comes from the piece’s sticker colors. All target fits see the same physical changes in displacement and sticker agreement for every candidate turn. Only the context supplied by the frozen encoder differs.

We crossed **3D-trained versus random weights** with **correct versus rewired edges**. Rewiring preserved piece type, fixedness and static degree, and reassigned the dynamic home links within the same strata. We refitted each head on the same edge convention used at evaluation. Every condition used the same 128 target puzzles per dimension, a width-four beam, an eight-turn cap and no finishing table.

![Complete solve rates and paired graph interactions](encoder/results/encoder_transfer.png)

*Figure 2. The question is how much more the trained encoder loses from rewiring than a random encoder loses. This interaction subtracts the benefit of the correct geometry already present with random weights.*

On the initial 5D set, correct edges raised the pretrained model’s solve rate by **22.3 percentage points** and the random model’s by **10.9**. Computed before rounding, the difference was **11.3 points** (95% paired bootstrap interval 3.5–19.1). The corresponding 4D difference was **6.3 points** (0.4–12.1). A head using only the four physical changes solved 31 and 32 of the 128 5D starts. We resampled whole puzzles after averaging the paired outcomes of the two fits. The intervals condition on these fits and one pretrained encoder. [All counts, methods and contrasts](encoder/README.md)

<!-- page -->

## Which weights carry the relationship?

We left the target graph intact and cycled the learned weight blocks for three relations: geometric neighbor, home slot and reverse home slot. The self branch, feature vectors and all parameter values were preserved. Only their assignment to edge types changed. Each condition got a fresh target head. On the first 5D set, the intact pretrained encoder solved **71 and 73** puzzles; the cycled version solved **57 and 61**. Cycling random encoder blocks cost just 1.2 points on average. Pretraining increased sensitivity to the relation assignment by **9.0 points** (95% interval 3.5–14.8). [Weight intervention](encoder/relation_protocol.md)

**Fresh 5D replication.** We locked the two comparisons and evaluated the existing heads on 128 new scrambles, disjoint from both training sets and the original test. With the real graph, the pretrained encoder solved 80 and 76 cases across the two fits. With rewired edges, it solved 53 and 53. Random encoders solved 53 and 63 on the real graph, 48 and 50 on the rewired graph. The interaction between pretraining and correct edges was **+12.5 points** (97.5% interval +3.9 to +21.1, adjusted for the two comparisons). The relation-weight cycling interaction was **+7.4 points** (−1.2 to +16.0 on the same adjustment). The topology result replicated. The additional claim about the individual weight assignments remains tentative. [Locked replication design](encoder/replication_protocol.md) · [Fresh outcomes](encoder/results/replication_summary.json)

**A smaller graph gives a different answer.** A second 3D-trained policy scores a turn by passing messages over parallel nine-cubie face grids. We evaluated this policy directly with no target fitting. With all three source seeds frozen, disrupting half the real edges across eight degree-preserving layouts cost **4.2 points** in 4D (2.0–6.5) and **1.4 points** in 5D (−0.9–3.6). We then retrained equal-parameter models on 3D with a fixed rewired grid throughout. The true-layout advantage was **0.5 points** in 4D (−4.2–4.9) and **1.8** in 5D (−2.6–6.0). Good target solve rates alone would have obscured how little these comparisons establish about the physical face grid. [Frozen-grid interventions](interventions/README.md) · [Matched source retraining](controls/README.md)

**A complete 5D solve from the cubie-slot encoder.** This is case 3 of the initial suite. The search received only the scrambled colors. Its six moves take a different order from reversing the generating scramble.

| | Signed quarter-turns, applied left to right |
|---|---|
| Scramble | `eCd eAC CBd bDe aDe bDe` |
| Learned encoder + fitted head | `aDE bDe bDe CBD eAc eCD` |

The first letter selects the outer layer. The next two give the signed directions for the rotation. Uppercase denotes the positive axis, lowercase the negative. For example, `eCd` holds the negative E layer and rotates +C toward −D. All 810 stickers matched the goal after independent replay. [Full records and solver](encoder/README.md)

<!-- page -->

## Can the network learn the move graph itself?

In the encoder experiment, the simulator supplied each legal turn’s effect. Here we withheld that effect and trained a graph-attention model to predict the next sticker colors from **768 observed 3D transitions**. Each sticker on the turned layer could receive a color from any sticker on that layer. A shared pair of small neural networks scored sender and receiver positions in the signed rotation plane. A single learned edge weight multiplied the squared distance between their coordinates outside the plane. Its initial value was zero, and training could choose either sign. We supplied the layer, signed axes and coordinate features. The training loss saw colors alone.

All three fits learned a negative weight (−1.07 to −1.20). Choosing the strongest incoming edge then recovered **every turned-layer sender**, 3,888/3,888 in 4D and 35,640/35,640 in 5D. These are exhaustive checks over all 48 and 120 generators on distinct sticker IDs. The variants trained with the weight fixed at zero learned all 12 source moves, yet recovered **zero complete actions** in either target dimension. Zeroing the coefficient after training gave the same failure. The network needs a way to distinguish stickers that coincide in the rotation plane but lie at different coordinates elsewhere.

![Attention assigned to possible sticker senders for a single 5D move](routing/results/senders.png)

*Figure 3. The receiver’s nine pictured candidates occupy the same location in the turn plane. Numbers are percentages of its total incoming attention over all 297 layer stickers. With the fitted weight, the correct sender receives 94.6%. With that weight set to zero, all nine receive 4.75% each. The remaining attention goes to candidates outside the picture.*

The model learned a local copying rule in supplied coordinates. All target moves repeat the same local planar motion across additional coordinates. A two-line analytic rotation also recovers every move. Both models therefore share an exact solution to this local prediction task. [Layer model, inputs, and interventions](routing/README.md)

<!-- page -->

## From learned sticker edges to full solutions

We replaced the simulator in a planner with the frozen graph’s predicted sender for each sticker. A width-16 beam ranked successor states by correct sticker count. It could attach up to two reverse turns from a table generated by inverting the learned permutations. Given only the scrambled state, the planner found **91/128 complete 4D solutions** and **103/128 complete 5D solutions** within eight moves. The analytic rotation produced identical results under this planner. A self-copy model solved zero. A network trained with reversed turn directions proposed 91 and 103 apparent solutions in its own simulator; independent replay rejected every one. This separates learning how a turn works from learning which turn to choose. The policy experiment used a different search budget. [Planner and complete paths](routing/results/paths.jsonl)

**How one graph message copies a sticker.** In the sparse PyTorch Geometric implementation, an edge carries its sender’s observed color vector, scaled by its receiver-normalized attention. This version supplies edges inside coordinate-compatible groups. We verified its sparse aggregation against the dense block implementation and the reference permutations for all 180 moves across 3D, 4D and 5D. The preceding whole-layer experiment relaxes that grouping. [Runnable PyG layer and numerical checks](pyg/README.md)

```python
weights = softmax(score, destination, num_nodes=len(coords))
out = self.propagate(edge_index, x=colors, weight=weights,
                     size=(len(coords), len(coords)))
```

```python
def message(self, x_j, weight):
    return weight[:, None] * x_j
```

**Scope and related work.** These are full solves of short, all-axis scrambles on side-three puzzles. Longer 20- and 80-turn starts remain difficult for the learned policies. The earlier study includes complete classical reference solutions for those starts. [Long-scramble results and move sequences](../dimension_transfer/README.md)

Prior work inferred interaction graphs from observed dynamics, built symmetry-aware networks for the ordinary Rubik’s cube, and used learned search on larger three-dimensional cubes. Our contribution is to cross source learning with controlled changes to edge endpoints and relation-specific weights on *higher-dimensional* twisty puzzles, then verify the learned move graph and its complete solves. [Kipf et al., ICML 2018](https://proceedings.mlr.press/v80/kipf18a.html) · [Krutský and Šír, IEEE TNNLS 2025](https://doi.org/10.1109/TNNLS.2025.3599009) · [Chervov et al., NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/fb82011040977c7712409fbdb5456647-Abstract-Conference.html)
