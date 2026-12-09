# Learn which neighboring pieces have moved together

The 4D graph has the 16 corners and 32 edge midpoints of a side-three tesseract as nodes. Each carries at least three labeled sticker directions. These determine its relative orientation as a signed proper rotation in four dimensions: the missing axis, if any, is determined by the other three and positive determinant. The same construction applies to 3D corners and two-sticker edge pieces. The code decodes these orientations from the observed sticker colors. A breadth-first table on the proper rotation group measures how many coordinate-plane quarter-turns separate any two frames. This is a distance between orientations, not the full puzzle solution distance.

Connect corners to their adjoining edge midpoints. A first message pass measures how many immediate neighbors have the same frame. For every legal action, a second pass collects the change in frame distance for individual pieces and for one- and two-hop contacts crossing the turned layer. Each contact reports its before/after distance, capped at four, and a three-bin measure of neighborhood agreement. A fitted lookup maps these reports to message vectors. A shared move head scores their aggregate. The implementation pools histograms first and applies a linear map to them, which gives exactly the same result as summing learned one-hot embeddings of all the individual messages. The whole-puzzle search advances all 216 stickers, including the cubies outside the graph. [Model and feature construction](pose.py)

Training used 8,192 disjoint source walk endpoints per dimension and 1,024 separate validation endpoints. Besides the inverse of the last generating action, the training label accepts an earlier inverse when that action commutes with all subsequent moves in the suffix. All solving runs receive only the final sticker state. The node-only control removes both graph passes at the same nominal layer sizes. The source-trained weights see ordinary 3D data only. [Training](train.py) · [Fixed search protocol](protocol.md)

At width four, the hand-scored contact rule solved 123 of 192 initial 4D starts, the frozen 3D contact network 142, and its 4D-trained counterpart 168. A tuned individual-piece PDB heuristic solved 34. The 3D network and classical rule both know the same rotation geometry. On a distinct 192-start confirmation, the counts were 119, 137 and 162 for the rule, 3D network and 4D network, respectively. At width 64 the hand-coded solver reached 167 on confirmation. These counts concern an identical width-four search where specified. [Paired intervals](results/paired.json) · [Complete initial and confirmation metrics](results/summary.json)

The stronger resource controls use compiled graph operations, an exact radius-three goal table queried for all generated children, validation-selected widths and a common time allowance of 15 ms CPU per individual case. Returned words are accepted only before the deadline and after independent replay. The first full network solved 167/192, the compiled hand rule 160/192, with a paired 97.5% interval on the difference spanning zero. We then fitted a compact linear-message network and an eight-channel alternative. Classical and graph solvers on the new holdout each had their width and scores selected on a separate validation set. [Timing design](timed_protocol.md) · [First timed trial](results/timed_summary.json) · [New compact model design](linear_protocol.md) · [Compact-model results](results/compact_budget_summary.json)

The locked fresh 384-puzzle confirmation used 128 starts per generating length at 8, 10 and 12. The best compact source-trained network solved 332, the 4D compact version 353, and the selected classical rule 298; all three used width 32. In a separate timing repeat against all four hand-contact families, the best classical score was 299, the source compact model 333 and the 4D compact model 352. [Full replication outcomes](results/replication_summary.json) · [All hand-contact comparisons](results/alternative_hand.json)

## Reproduce

Run from this folder within the arbCube checkout with CPU PyTorch, NumPy and a C++17 compiler. Use the sibling pdb and optimal folders for the shared exact component distances. To use an alternative checkout, pass its absolute path to each script with `--repo`.

```sh
python train.py
python evaluate.py
python summarize.py
python timed.py
python compact.py
python timed.py --compact
python replicate.py
python audit_hand.py
python check_splits.py
```

The C++ kernel is compiled to an automatically removed temporary directory. Its histogram output is algebraically equivalent to the Python histogram in pose.py; the compact solver also checks its native scalar scores against the trained PyTorch weights. Recorded timed outcomes may vary by machine and load. The raw JSONL retains every scramble, state, full solution or failure, and per-case timings.
