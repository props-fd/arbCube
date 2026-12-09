# Larger-data comparison

The initial low-data experiment deliberately gave each solver 32, 256, or 1,024 four-dimensional training puzzles per side. It measured whether three-dimensional pretraining gave the model an early advantage. Those budgets were choices in the experiment. This extension measures performance when both three-dimensional demonstrations and simulator-generated four-dimensional labels are abundant.

At 131,072 four-dimensional training puzzles per size, the pretrained model solved 68.64% versus 63.32% from scratch on 1,536 fresh held-out puzzles, averaged across three seeds. The paired difference was +5.32 percentage points (95% interval +4.12 to +6.53). On the same test set, four passes over 32,768 examples at equal update count yielded +5.79 points. Across all three schedules we replayed 17,986 successful paths.

## How much data is available?

| Quantity | Complete archive | Used for source training in this extension |
|---|---:|---:|
| Complete solutions from distinct native 3 × 3 × 3 starts | 110,000 | 100,000 trajectories |
| Recorded face-turn decisions | 6,783,187 | One sampled quarter-turn decision per training trajectory |
| Expanded quarter-turn decisions | 7,845,654 | 100,000 sampled decisions per side |

The `training.seq.*` records give an alternative view of the same paths. We verified that the action streams matched across both formats for all eleven shards. Each `#` marks the end of a path. The chosen ten source-training shards contain 6,165,771 original face turns (7,131,550 quarter turns). We reserved the 10,000 solutions in shard 99. Decisions along one trajectory share much of their history, and different trajectories can visit the same state. The one-decision sampling scheme distributes a fixed source-training budget across the entire set of training trajectories. [Corpus counts by shard](corpus-inventory.json) · [Sampling and geometric replay](SOURCE.md)

The original arbCube progress experiment had also generated much larger simulated datasets. Its archived side-three, four-dimensional experiment first reached its solve threshold after 100,000 states seen for all five pretrained runs and 200,000–500,000 for the five scratch runs. That experiment used a different graph, legal-move convention, search width and test set. Its archived weights and learning curves do not supply another set of four-dimensional human demonstrations. [Earlier simulator and training logs](../../../cubetransfer.zip)

## Experiment

Pretrain on 100,000 demonstration decisions per side, then train on 16,384 simulated three-dimensional scrambles of the corresponding side mixed with 4,096 of those decisions. The original moves were produced by a computer implementing a human solving method on an ordinary cube. The demonstration moves are projected onto three-dimensional cubes of sides two, four and five. Every evaluation task is a full four-dimensional solve.

Both the pretrained and scratch models use the same four-dimensional data, optimizer and example order for each paired seed. The one-pass 32,768-example condition uses 512 updates. The four-pass 32,768-example and one-pass 131,072-example conditions each use 2,048 updates. The two longer schedules start identically; over the remaining three blocks, the larger schedule supplies fresh puzzles at the same update count. A fresh cohort of 1,536 held-out puzzles is used to compare methods and training settings as described in the [full-solution evaluation protocol](eval-protocol.md). Each size has its own 384 test puzzles. Seeds and schedules repeat the same test endpoints within a size.

[Complete full-solution results and paired intervals](eval_results/summary.json) · [Every scramble, returned solution or failure (ZIP)](eval_results/full-solutions.zip)

## Reproduce the extension

Start in the pretraining-by-size experiment directory. The preceding experiment’s endpoint digests and test records are bundled in the checkout. The source corpus is installed through the existing arbCube data loader. Native graph features and source replay require a C++17 compiler. Runtime and temporary disk requirements vary by side and by the numerical libraries on the machine.

```sh
python scaled/corpus_count.py ../../data/raw/cfop-v1/dataset --output scaled/corpus-inventory.json
python scaled/make_solve_cases.py
python scaled/source_train.py --data ../../data/raw/cfop-v1/dataset
python scaled/target.py --method scratch
python scaled/target.py --method transfer
```

Train the fresh-puzzle branch from the corresponding initial weights. It reproduces the first 512 updates and verifies the shared checkpoint before continuing. [Target budgets and generator](target-protocol.md)

```sh
python scaled/target_fresh.py --method scratch
python scaled/target_fresh.py --method transfer
python scaled/audit_targets.py
```

```sh
for side in 2 3 4 5; do
    for arm in scratch transfer; do
        python scaled/paired_solves.py --size "$side" --arm "$arm"
    done
done
python scaled/paired_solves.py --summarize
python verify_graph.py --scaled --output scaled/check-graph.json
python scaled/draw_scale.py
python build_pdf.py
```
