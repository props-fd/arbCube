# Predicting a human speedcuber’s next move

The policy reads a 54-sticker cube in Kociemba URFDLB face-row-major order. Its outputs are the next turn (27 classes), stage (cross, four F2L pairs, OLL, PLL), and remaining actions along the human solution. Move IDs run through URFDLBxyz, with clockwise, half-turn and inverse for each. The last nine actions change the viewing frame. Some rotations and outer turns are the components used to represent wide or slice turns. The source data record the distinction.

The 4,505 human training solves supply 283,146 decisions. The 1,453 validation solves supply 94,296 decisions and the 1,764 held-out solves from 65 separate athletes supply 108,566 decisions. A separate human-judge split contains 2,367 solves. The candidate policies use training and validation only during fitting and model selection.

## Model families and comparisons

The base relational graph convolution applies separate mean aggregations to neighboring stickers on a face and to stickers on the same physical piece. The Graph Isomorphism Network with Edge features adds learned relation embeddings before summing nonlinear messages. The Graph Attention Network version 2 computes source- and destination-dependent attention on physical neighbors and self loops. The flat multilayer perceptron takes a one-hot sticker vector. The Transformer receives the same sticker colors and distinct slot embeddings as the graph models. The graph and Transformer encoders use 24 channels and two layers. All five models train three supervised heads. Remaining actions are scaled by 30 in the loss, yielding weights of 1, 0.5 and 0.5 for move cross entropy, stage cross entropy and scaled remaining-length squared error. Move negative log likelihood on validation selects the checkpoint.

The initial matched-budget comparison uses up to 32,768 synthetic pretraining decisions and three 110,592-example passes sampled from real training decisions, collectively covering 219,285 real decision rows. It augments each observation with a random signed spatial permutation and the matching color and turn relabelings. All 48 transformations preserve the geometric action rules, including the direction changes reflections impose. The augmentation assumes symmetry of human action choices, and this assumption performs poorly in the observed hand frame. A separate experiment averages 48 predictions after returning them to the observed frame. Three controlled ablations remove cubie edges, augmentation, and synthetic pretraining. The larger no-augmentation experiment visits all 435,001 synthetic decisions once and all 283,146 human decisions twice. The intermediate control uses the same two complete human passes and 32,768 synthetic examples.

The history-conditioned relational graph convolution includes the two preceding moves, a classical interpolated move trigram fitted on human training solves, and separate pooled features for every face and its moving layer. Its control replaces relational averaging with identity messages and retains the parameters, prior, readout, history and loss. A matched 10%, 50%, 100% real-data experiment samples **whole training solves** and fixes the number of training decisions presented at 331,776 for each fit. The full model covers every eligible human training decision. These history models train on human data only. The history-conditioned comparison was added after the initial state-only experiment.

## Reproduce the results

Install NumPy, PyTorch, Matplotlib and PyTorch Geometric in the same Python environment. Run these commands from the model directory after building the staged dataset in the adjacent `data` directory. The first command retrains the five main architectures and three ablations, replacing their packaged checkpoints and results. Omitting `--refit` resumes runs with missing result files.

```sh
python run_suite.py all --refit
python baselines.py
python train.py --name rgcn_full_human_small_pre --no-augment --pre-examples 32768 --epoch-examples 9999999 --epochs 2
python train.py --name rgcn_full_pre --no-augment --pre-examples 9999999 --epoch-examples 9999999 --epochs 2
python history_train.py --name history_graph
python history_train.py --name history_self --self-only
python history_train.py --name history_10pct --fraction .1
python history_train.py --name history_50pct --fraction .5
python history_train.py --name history_graph_long --epochs 15
python history_train.py --name history_self_long --self-only --epochs 15
python compare_policy.py
python boosted_baseline.py
python boosted_baseline.py --rounds 200 --name boosted_baseline_long
python boosted_progress.py
python history_slices.py
python evaluate_blend.py
python explain.py
python explain.py --history
python summarize.py
```

`model_comparison.tsv` reports full and per-stage metrics, rotation and face-turn subsets, and speed groups. The skill label comes from the athlete's recorded official average personal best. `paired_intervals.json` resamples the 65 held-out athletes, keeping all of each athlete's solves together. Those confidence intervals condition on a trained seed.

`explanations.json` and `history_explanations.json` contain actual PyTorch Geometric GNNExplainer edge masks for 30 distinct held-out solves. Candidates are F2L decisions within four moves of a labeled stage boundary. We require a single identifiable newly solved corner–edge pair and map its constituent colors back to the sticker slots at the decision point. The PyG message-passing wrapper reproduces the trained dense implementation to within 0.00001 in logits. The edge comparison asks what fraction of the highest-masked edges touch the identified pair, compared with the fraction of all graph edges touching it. The first deterministic case is shown in `f2l_explanation.png`.

The state-aware classical benchmark uses gradient-boosted trees (XGBoost 2.1.4 and SciPy 1.15.3) from a separate process. It starts from the same human-trained move trigram and fits its errors using 92 observed inputs, including the current 54 sticker colors, center orientation, history and geometric progress features such as completed corner–edge pairs around each candidate cross. Both tree and graph baselines use the same train, validation, and test groups. For remaining-length and stage baselines the trees directly fit the targets.

The classical planning adapter opens a persistent subprocess so PyTorch and XGBoost can coexist even if a macOS environment ships two OpenMP runtimes. Set `TWISTY_XGBOOST_PATH` only when the XGBoost package lives in a separate directory. The default worker uses the caller's Python interpreter. For example, run `with load_boosted_policy() as model` and then `model.predict(states, recent)` to get move and stage log probabilities and remaining action count.

## Use a checkpoint

```python
import numpy as np
from policy import load_policy, predict
from history_policy import open_history_policy, predict_history

state = np.repeat(np.arange(6), 9)[None, :]
state_model = load_policy("checkpoints/rgcn_full_pre.pt")
move_logits, stage_logits, remaining = predict(state, state_model)

history_model = open_history_policy("checkpoints/history_graph.pt")
context = np.array([[27, 27]])  # no previous turns at the root
move_logits, stage_logits, remaining = predict_history(state, context, history_model)
```

## Piece-level graph extension

See the [piece-level graph study and reproduction commands](CUBIE_EXPERIMENT.md) for the physical corner–edge graph, degree-preserving rewiring, feature-matched boosted trees, further training on the same human solves, and the state novelty analysis.
