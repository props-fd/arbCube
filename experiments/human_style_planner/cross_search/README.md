# How much does the cross generator constrain the graph?

This exploratory extension uses the same 240 official scrambles and the same 42 multi-human starts as the other development rounds. After measuring opening coverage of the original proposals, we fixed a new candidate rule and reran the existing policies. Each face may add up to four short crosses with different first turns. Legal pair and last-layer continuations, beam width, trained models, and ordinary search weights remain those of the corresponding baseline.

A four-edge pattern database tracks the distinguished face sticker on each of the four cross edges. Its location has 24 possibilities, identifying both the edge slot and flip. A backward breadth-first traversal finds the exact remaining half-turn distance for each of 190,080 physical states per cross color. For each first turn the oracle follows strictly decreasing distances. Completed candidates are at most one turn longer than optimal for that cross. The full planner validates each stage and the final state. A fresh process builds the tables before measuring warm solve time.

Run from the project root with Node and the solver Python dependencies installed.

```sh
python cross_search/run.py data/wca_benchmark.jsonl cross_search/results/short_piece.jsonl --method short_piece
python cross_search/run.py data/wca_benchmark.jsonl cross_search/results/short_tree.jsonl --method short_tree
python human_agreement/candidate_coverage.py --expanded
```

The root report compares canonical style, emitted face turns and agreement with real recorded opening decisions. These searches were studied after inspecting the original benchmark.

The combined experiment uses a fixed 50/50 average of the learned held-grip and initial-frame frequency costs, plus a small length penalty. Each of the following methods uses the same short cross offers. The graph arm uses the single-seed checkpoint. The prior-alone control uses only the training-fold four-move sequence prior. For the tree arms, install the tree dependencies from the root requirements.

```sh
python cross_search/run.py data/wca_benchmark.jsonl cross_search/results/combined_piece.jsonl --method combined_piece
python cross_search/run.py data/wca_benchmark.jsonl cross_search/results/combined_rewired.jsonl --method combined_rewired
python cross_search/run.py data/wca_benchmark.jsonl cross_search/results/combined_prior.jsonl --method combined_prior
python cross_search/run.py data/wca_benchmark.jsonl cross_search/results/combined_tree.jsonl --method combined_tree
python cross_search/run.py data/wca_benchmark.jsonl cross_search/results/combined_piece_tree.jsonl --method combined_piece_tree
python cross_search/score.py
python cross_search/verify_cli.py
```

The summary contains paired differences on the same 240 official scrambles and both emitted and canonical style scores. Warm timings assume the human policy, JavaScript generator, and cross tables are loaded. The cold check includes startup and table construction on 12 evenly spaced starts and compares every printed instruction against the archived plan.
