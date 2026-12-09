# Reproduce the arbCube experiments

The experiment runner reads the simulator, CFOP parser, pretrained imitation MLP and transfer archive from arbCube commit `4b871796cbbf1f84b22fb4e492448ca2faf9e4b6`. It extracts those files from the local Git object database with `git archive`. This works in a checkout with uncommitted edits or an older branch. The commit must be available locally. For a shallow clone that lacks the commit, fetch the relevant history from arbCube’s origin.

## Setup

From the repository root, create an experiment-specific Python 3.12 environment. The existing project environment can remain active for other work.

```sh
uv venv experiments/last_layer/cache/replay-venv --python 3.12
uv pip install --python experiments/last_layer/cache/replay-venv/bin/python -r experiments/requirements.txt
export PYTHON="$(pwd)/experiments/last_layer/cache/replay-venv/bin/python"
```

The runner defaults to `python`. Use `PYTHON` to set a single interpreter, or set `DATA_PYTHON`, `TRAIN_PYTHON` and `PYG_PYTHON` individually to replay with the package versions in the table below. Each variable accepts the path to an executable. A POSIX system with Bash, Git and tar can run the harness. The CPU models run locally.

## Solve a last-layer position

```sh
bash experiments/reproduce.sh solve
bash experiments/reproduce.sh solve --scramble "U R U B U' B' R'"
```

The argument is a scramble applied to a solved cube. The example moves leave the first two layers solved. The demo uses the packaged ranking checkpoint and produces a replay-verified sequence of outer face turns. It requires NumPy, PyTorch and the pinned simulator. It works before any training or data download.

## Run every experiment

```sh
bash experiments/reproduce.sh all
```

The source and all fresh results go under `experiments/last_layer/cache/reproduction/`. The two sets of newly generated results are `experiments/last_layer/results/` and `experiments/transfer_audit/results/` **inside that run directory**. The reference results distributed with the experiment stay available for comparison. Set `RUN_DIR` to an empty directory, or an existing run created by this harness, to select another output location. Later invocations with the same `RUN_DIR` refresh the selected stage’s outputs. Use separate directories for simultaneous independent runs.

The default raw-data location is `data/raw/cfop-v1/`. With no existing shards, the `raw` stage downloads version 1 of the Kaggle corpus there. It verifies SHA-256 digests for all eleven complete-solution shards. Set `RAW_DIR` to an existing dataset tree to run offline. Set `SOURCE_REPO` to the path of an arbCube Git clone when launching the experiment folder from an export. An external raw-data path and run directory can be selected as follows.

```sh
SOURCE_REPO=/path/to/arbCube RAW_DIR=/path/to/cfop-v1 RUN_DIR=/tmp/cube-run \
    bash experiments/reproduce.sh all
```

Individual stages accept the same environment variables. Set them in the shell for a sequence of runs, then invoke each stage with `bash experiments/reproduce.sh STAGE`.

| Stage | Inputs | Outputs or check |
|---|---|---|
| `prepare` | local Git commit | Isolated pinned source tree and transfer ZIP |
| `raw` | local shards or Kaggle access | Checks eleven complete-solution shards |
| `graph` | raw dataset | Mined library, adjacency, exact joint and projected distances |
| `timing` | graph and packaged ranking checkpoint | On-demand search timing with startup and table construction outside the timer |
| `library` | raw dataset, graph | Twelve random libraries, four BPE vocabularies, exhaustive lookup replay |
| `train` | graph | Three seeds for four value estimators |
| `rank` | graph | Three seeds for five search-priority models |
| `pyg` | graph, train and rank outputs | Explicit PyG message-passing equivalence on held-out states |
| `evaluate` | graph, train and rank outputs | Paired A* search outcomes on held-out starts |
| `full` | raw dataset, graph, train outputs, pinned MLP | Full-scramble search and handoff comparison |
| `figures` | graph, rank and search outputs | Last-layer plots and example |
| `transfer` | pinned transfer ZIP | Narrow- and wide-beam replay on common starts, CSVs and transfer plot |
| `prospective` | transfer narrow-beam start list, pinned transfer ZIP | 320 fresh transfer starts, endpoint disjointness check and paired results |

Each invocation prepares the pinned artifacts automatically. `all` executes the rows in dependency order. The retained evidence and the generated files contain per-start records, random seeds, model-selection criteria and environment metadata. [Last-layer library analysis](last_layer/library_results.md) · [Transfer protocol](transfer_audit/prospective_protocol.md)

## Recorded CPU environments

| Stages | Python | Packages recorded in the original run |
|---|---|---|
| `raw`, `graph`, `library` | 3.12.8 | NumPy 2.5.4, tokenizers 0.23.3, KaggleHub 1.0.3 |
| `train`, `rank`, `timing`, `transfer`, `prospective` | 3.10.20 | PyTorch 2.12.0, NumPy 2.2.6, Matplotlib 3.10.9 |
| `evaluate`, `figures` | 3.12.8 | NumPy 2.5.4, Matplotlib 3.11.2 |
| `pyg`, `full` | 3.9.6 | PyTorch 2.8.0, PyTorch Geometric 2.6.1, NumPy 2.0.2, SciPy 1.13.0, Matplotlib 3.9.4 |

The single-environment requirements combine the training and PyG dependencies with the BPE and dataset packages. Floating-point training, tie-breaks and run times can vary with the interpreter, PyTorch build and hardware. For a deterministic data check, the recorded graph contains 62,208 states, 19 actions and 1,181,952 directed edges. The stored NPZ SHA-256 in the original environment is `47aafcfe87418b52c1feace1656c5349a51f34f6a876aee0a389c83fb217df31`.
