# Which parts of a 3D move policy carry over to four dimensions?

Fine-tuning the full 3³ policy on 2,048 distinct 4D states solved **65.6%** of the depth-six starts across three seeds. The same architecture trained from scratch solved **34.4%**. The paired advantage was 31.3 percentage points (95% interval 21.4 to 41.7). The source encoder retained measurable value even when frozen and given a fresh move head.

A 3³-trained network can score each of the 48 legal quarter turns on a 3⁴ cube without changing its parameter shapes. We tested where this ability resides by swapping two components before adapting the policy to 4D. In each comparison the same target states, optimizer steps, random initializations for the replaced modules, and evaluation starts are used within a seed.

**Encoder.** A linear input layer and four relational message-passing layers operate on cubie slots. **Move head.** A shared network scores each legal turn from its source and destination slot representations, predicted changes in distance to home and sticker agreement, and fixed generator attributes. The simulator supplies these move permutations and physical features even for randomly initialized networks. The regime names identify the source of the initial weights. All heads learn during adaptation. “Frozen” holds the encoder parameters fixed. The value head and calibration are unused throughout.

| Regime | Encoder at step 0 | Head at step 0 | Trainable components |
|---|---|---|---|
| Scratch | Random | Random | Encoder and head |
| Head only | Random | 3D | Encoder and head |
| Encoder only | 3D | Random | Encoder and head |
| Fine-tune | 3D | 3D | Encoder and head |
| Frozen random | Random | Random | Head |
| Frozen source | 3D | Random | Head |

## Experiment

For each of three seeded initializations and target samples (41, 73, 109), we trained on 2,048 distinct 4D endpoints, taking intermediate measurements before training and after 512 endpoints. Each endpoint is the end of a canonical random walk of length 2–8. One pass in fixed batches of 16 gives 32 and 128 optimizer steps at the respective checkpoints. We used the archive's learning rate of 0.001 and AdamW, and trained with cross-entropy on the inverse of the generating walk's final move. Each condition receives the entire batch sequence for its seed. Training and evaluation exclude all 4D start hashes from the earlier transfer audit. Every training set additionally excludes the 448 shared test starts and duplicate training endpoints.

The classification suite contains 64 test walks per generating depth from 2 to 8. We report the average rank of the labeled undo move (lower is better) and its top-1 accuracy. Within absolute logit tolerance 0.000001, ties receive average rank and fractional top-1 credit. Different actions may also lead toward a solution, so the classification metric measures agreement with a particular known return path. For all 64 depth-six test starts, we also search from the endpoint through to the solved cube with the archive's cumulative log-policy beam, width four and at most eight quarter turns. Every successful complete solution is replayed in the simulator.

## Results

| Regime | Solved at 0 states | Solved at 512 | Solved at 2,048 | Inverse-move top-1 at 2,048 | Mean inverse rank at 2,048 |
|---|---:|---:|---:|---:|---:|
| Scratch | 2.6% | 30.2% | 34.4% | 54.1% | 3.19 |
| Head only | 24.0% | 29.7% | 36.5% | 55.1% | 3.15 |
| Encoder only | 0.0% | 27.6% | 42.7% | 56.0% | 3.11 |
| Fine-tune | 42.2% | 46.4% | 65.6% | 62.5% | 2.44 |
| Frozen random | 2.6% | 29.2% | 37.0% | 55.0% | 3.15 |
| Frozen source | 0.0% | 27.1% | 47.9% | 56.8% | 2.91 |

![Mean top-1 accuracy and full solve rate by weight initialization and amount of adaptation. Lines span the three training seeds.](results/transfer_components.png)

**A pretrained head carries an immediate advantage.** With a random encoder, a source head already solved 24.0% of starts before adaptation. With the source encoder attached, that rose to 42.2%. After 2,048 target states the head-only advantage over scratch was just 2.1 points (−2.1 to +6.2).

**The encoder carries information that a new head can use.** With both encoders frozen and the same fresh head initialization, the pretrained encoder yielded a 10.9-point advantage at 2,048 target states (+5.2 to +17.2). Each frozen-encoder model trained 66,945 parameters. Each jointly adapted model trained 333,441.

**Keeping the two source components together helped most.** At 2,048 states, the joint benefit exceeded the sum of the benefits of transplanting either component separately by 20.8 points (+8.9 to +32.8). This interaction is the full-transfer solve fraction minus the head-only and encoder-only fractions plus scratch. It measures complementarity under this architecture, data budget and optimizer. The three complete fine-tunes solved 44, 43 and 39 of the same 64 starts. The source model had solved 27 before adaptation.

The intervals above resample matched starts 10,000 times after averaging each start's paired difference over the three seeds. They describe uncertainty over starts conditional on these seeds and this one source checkpoint. Different seeds change both the training examples and the random initial weights. [Individual runs](results/metrics.csv) · [Paired contrasts](results/contrasts.csv) · [Encoder–head interaction](results/interaction.csv)

## Complete solutions and move notation

Each of the 54 evaluation records contains all 64 depth-six scrambles paired with their full returned solution, or `null` for a failed search. To read one trajectory, run `python show_path.py` from this directory. Use `--case`, `--seed`, `--regime` and `--training-states` to select a particular outcome. The command prints the original scramble, the known inverse path, and the path the policy actually found. The generator map is saved in metadata. [All search paths and inversion ranks](results/paths_ranks.jsonl) · [Generator definitions](results/metadata.json)

Read moves from left to right in the fixed coordinate frame X, Y, Z, W. For example, `X-[YZ+]` turns the negative-X outer layer by 90° in the YZ plane, sending the positive Y axis toward positive Z. `X-[YZ-]` is its inverse. The other two coordinate axes are fixed during each rotation. A different legal return path can end at the same solved cube.

For case 4 the seed-41 fine-tuned model solved the entire scramble in six turns. The generating walk includes all four coordinate axes.

```text
Scramble   X-[ZW+] Z+[YW+] W+[YZ-] W+[XY+] Z-[XY+] Y+[XZ-]
Solution   Y+[XZ+] W+[XY-] Z-[XY-] W+[YZ+] Z+[YW-] X-[ZW-]
```

The replay check covered 1,009 successful paths among 3,456 search attempts. There are 64 unique search starts shared across all attempts and checkpoints. The retained seed-41 model reproduced its recorded evaluation paths and inversion ranks when regenerated from the archived source and saved training records. [Adapted checkpoint](results/finetuned_seed41.pt)

## Relationship to prior work

Transplanting and freezing network components has long been used to distinguish transferable features from dependence between layers. An explicit symmetry-aware neural architecture has also been evaluated on the ordinary Rubik's Cube. This experiment asks a narrower question about head and encoder reuse when move scorers encounter an additional spatial dimension and the number of quarter turns grows from 12 to 48. [Yosinski et al., NeurIPS 2014](https://papers.nips.cc/paper_files/paper/2014/hash/532a2f85b6977104bc93f8580abbb330-Abstract.html) · [Krutský and Šír, IEEE TNNLS 2025](https://doi.org/10.1109/TNNLS.2025.3599009)

MagicCube4D and Hatch's general-dimensional program establish constructive solving for the higher-dimensional puzzle. Chervov and colleagues tested learned search on larger three-dimensional cubes and other Cayley graphs. Here we measure how quickly a policy trained on 3³ can adapt to one fixed-frame quarter-turn version of 3⁴. The evaluated starts come from short walks and the same target generator family as the training data. [MagicCube4D](https://superliminal.com/cube/) · [Hatch's solver](https://www.plunk.org/~hatch/MagicCubeNdSolve/) · [Chervov et al., NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/fb82011040977c7712409fbdb5456647-Abstract-Conference.html)

## Reproduction

From this directory in the arbCube repository, run the commands below in a Python environment with NumPy, PyTorch, and Matplotlib. The audit's original case records and the repository's `cubetransfer.zip` are the only data inputs. The experiment used NumPy 2.2.6, PyTorch 2.12.0, a single CPU thread and Python 3.10.20. Use `--archive` and `--prior-cases` when running outside a checkout.

```sh
python adapt.py
python summarize.py
python plot.py
python verify.py
python show_path.py
```
