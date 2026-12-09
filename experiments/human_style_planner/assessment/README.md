# Reproduce the assessment

Run these commands from the project root. The recorded analyses use Python 3.10.20, NumPy 2.2.6 and CPU PyTorch 2.12.0. Running a fresh planner also requires Node.js 18 or later. Install the solver dependencies with `python -m pip install -r solver/requirements.txt`.

## Score the released experiments

```sh
python assessment/analyze.py .
```

The script replays the complete solutions, checks that printed instructions match the returned turns, evaluates each solution with the independent human move predictor, and recomputes the matched comparisons. It reads the archived solver outputs, the primary DeepCubeA attempts and the included human predictor. It writes `assessment/results/per_solve.csv`, `system_metrics.json` and `paired_intervals.json`. A row with a timeout counts as an attempt. Move and style summaries use successful solves. For paired comparisons, read the common sample size in the results.

To measure the selected planner from a fresh Python process on each of 12 fixed official starts, including loading the checkpoint, starting Node.js and printing the verified solution, run the following. This creates `assessment/results/cold_cli_local.json`. Local timings depend on hardware. Commands for regenerating the graph and classical planner solutions are in the [solver guide](../solver/README.md).

```sh
python assessment/cold_time.py . --n 12 --name cold_cli_local
```

## Rebuild the human comparisons

```sh
python assessment/matched.py data/human_trajectories.jsonl.gz assessment/official_reconz_ids.json reproduction/matched
python assessment/human_judge.py data/human_trajectories.jsonl.gz reproduction/judge
```

The first command regenerates the frozen test set of 40 recorded solves from 40 athletes and the development set of 24 solves from 24 other athletes. It uses the release snapshot of 3,998 official regular 3×3 reco.nz identifiers and competition-associated CubeRoot sources. Each record links to the original reconstruction. The matching and source-data conventions are recorded in the [data guide](../data/README.md) and the [reco.nz official 3×3 index](https://reco.nz/?official=on&3x3=on).

The second command fits the independent human next-move predictor using only athletes assigned to the judge fold. The fit uses 2,330 solves from 41 athletes and the validation uses 37 solves from 7 additional athletes. The training log records its validation loss each epoch. The assessment script reads the released version at `assessment/results/style_judge.pt`. To score a freshly trained version, copy its checkpoint to that location in a separate copy of the project.

## Regenerate DeepCubeA on the same scrambles

The archived attempt records can be inspected and scored offline. A fresh search requires the official pretrained weights. Download the pinned approximately 56 MB checkpoint and verify its digest. This experiment uses the upstream Cube3 model and weighted A* search from revision `919489f14ecbbc80dc1bf1539ac0a462ffaca7c5`. The corresponding source subset and its MIT license are under `assessment/deepcube/official/`. [DeepCubeA upstream revision](https://github.com/forestagostinelli/DeepCubeA/tree/919489f14ecbbc80dc1bf1539ac0a462ffaca7c5) · [Original paper](https://doi.org/10.1038/s42256-019-0070-z)

```sh
mkdir -p reproduction/deepcube
curl -fL --retry 3 'https://raw.githubusercontent.com/forestagostinelli/DeepCubeA/919489f14ecbbc80dc1bf1539ac0a462ffaca7c5/saved_models/cube3/current/model_state_dict.pt' -o reproduction/deepcube/model_state_dict.pt
python -c "import hashlib, pathlib; assert hashlib.sha256(pathlib.Path('reproduction/deepcube/model_state_dict.pt').read_bytes()).hexdigest() == 'db03c4cab1e93341d27f9ed76b99684ea48553716ff8eb848e7e4a7cc7df9e04'"
python assessment/deepcube/run.py data/wca_benchmark.jsonl reproduction/deepcube/model_state_dict.pt reproduction/deepcube/primary.jsonl --limit 240 --threads 1 --weight 0.05 --batch 8 --budget 1.8
python assessment/deepcube/run.py data/wca_benchmark.jsonl reproduction/deepcube/model_state_dict.pt reproduction/deepcube/alternate.jsonl --limit 60 --threads 1 --weight 0.12 --batch 6 --budget 1.25
python assessment/deepcube/pool.py reproduction/deepcube/pools.jsonl reproduction/deepcube/primary.jsonl reproduction/deepcube/alternate.jsonl
```

Both runs use a short per-scramble wall-clock budget and one CPU thread. The timer is checked between search batches. Hardware speed and load affect completion rates and exact returned paths. The archived primary solved 124 of 240 official starts. The alternate solved 15 of its 60 starts. Each returned path passes independent sticker replay. These budgets describe this project's planner comparison and differ from the original paper's evaluation. An interrupted run resumes by skipping IDs already in its output, including recorded timeouts. Choose a fresh output filename when changing the settings.

The released `assessment/deepcube/pools.jsonl` freezes the 85 start IDs available when the reranking experiment ran, with candidates for 49. The pool command above instead includes all 240 attempts from the completed primary run. Use the frozen pool to reproduce the published reranking inputs. Each frozen pool record, including candidate paths and cumulative times, agrees with the corresponding archived attempts.
