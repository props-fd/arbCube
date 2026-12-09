# Can a graph policy improve optimal four-dimensional cube search?

We give a classical iterative-deepening A* solver different ways to order its legal turns. Lower bounds, exact goal table and path rules remain identical. Every result in this directory is a complete, independently certified shortest solution of the fixed-frame 3×3×3×3 puzzle. A change in node count therefore measures the work needed to finish the proof.

## What makes this a classical baseline

The solver identifies each piece by its sticker colors, encodes its current location and orientation, and precomputes its exact distance home in the one-piece relaxation. One admissible bound is the largest of these individual distances. For pieces of a given sticker count, one can also sum their individual distances and divide by the maximum number a single layer turn could affect, rounding up. We take the maximum across both kinds of bounds. Stronger variants also use every pair among the 24 two-sticker pieces: **276 two-piece pattern databases**, with **609,408 reachable entries**. Each table measures the exact distance to jointly solve both labeled pieces, dropping all others. We take their maximum as an additional admissible bound.

Later comparisons include a **72,665-state radius-three reverse BFS table**, containing exact paths to the solved state. The analogous radius-two table has 1,913 states. Every quarter-turn induces an odd permutation on the two-sticker cubie slots, a property verified on all 48 generators. This fixes the parity of the full solution length. Radius-three runs accordingly skip impossible limits. Sorting by cubie-pattern distances, or by a handmade measure of graph contacts a move repairs, gives two distinct classical orderings. The classical policies need no demonstrations or fitted weights.

At each visited state, IDA* generates canonical legal successors and discards those with lower bound greater than the remaining depth. It searches the survivors in the chosen order, stopping on an exact perimeter hit. We count an expansion whenever a state outside the exact perimeter generates successors. A complete failed depth iteration contributes expansions. The optimality claim also has an independent check: breadth-first search from the scrambled state meets a separately generated three-turn goal ball and rules out every length shorter than the replayed word.

## How the graph policies enter

The original cubie-slot encoder learned static physical-neighbor, home-slot and reverse-home messages. We used its frozen 3D weights with the existing seed-281 linear readout fitted on 1,024 4D examples. A squared one-piece PDB ordering proved a much stronger control than a random network. On the first 128 starts, blending ranks of that heuristic and the encoder reduced mean expansions from 104.0 to 91.3 (12.2%, paired 95% interval 1.1–20.0%). A 256-start confirmation with a bigger goal table and parity showed a 16.4% reduction (8.6–23.2%). Neural inference made both configurations slower. With all 276 coupled pair patterns, the old encoder’s expansion reduction disappeared (−2.3%, −5.8 to +1.7%). [First study](results/summary.json) · [Fresh confirmation](results/confirmation.json) · [Coupled-pattern stress test](results/pair_summary.json)

The contact graph instead represents relative rigid frames of neighboring pieces and how a turn changes their agreement. The second-round benchmark tuned the mixing weight for each policy and selected a pure learned ordering for the full 4D contact GNN. The IDA* lower bound remained the full set of exact single- and two-piece PDBs. On 256 fresh six/seven-turn scrambles the learned ordering reduced mean expansions from 12.46 with the best validation-selected handcrafted contacts to 7.88 (36.8%, 19.8–49.5%). A node-only graph typically needed 47.27 expansions. Every method found the same shortest lengths. The 3D-trained contact network transferred to these 4D states, but its 9.8% node advantage over hand contacts had interval −8.9 to +24.5%. [Initial contact comparison](results/contact_summary.json)

**An actual shortest word.** In case 143, the scramble was `cAd bAd DBC cAb dAc aBD DBc`. The learned contact ordering returned `DBC aBd dAC cAB DBc cAD bAD` in five expansions. The hand-contact ordering expanded 116 states. Both shortest solutions use seven turns. The search receives sticker colors; the scramble is retained for reproducibility. [All 256 scrambles, full paths and proof-work records](results/contact_paths.jsonl)

## CPU timing and faster messages

The first contact experiment used a Python feature pipeline. To check practical cost, the next 256-case test gave the hand scorer a direct C++ path computing only its six per-move repair/progress totals. The full GNN used the native categorical neighborhood histograms and its learned PyTorch readout. On this test the GNN reduced expansions from 24.04 to 14.99 (37.6%, 1.5–69.7%). The mean latencies were 2.31 ms for handcrafted contacts and 2.11 ms for the full GNN; the paired interval for time savings spanned zero. Against a classical two-piece-distance ordering, mean savings were 58.5% of expansions (49.4–69.7%) and 27.2% of elapsed time (12.4–36.1%). Mean costs reflect a long tail: the median expansion count of both hand contacts and the full GNN was four. [Native practical benchmark](results/practical_summary.json)

We additionally distilled the earlier large cubie encoder into a fast categorical graph scorer using the current piece, physical neighbors and home occupant. We trained the same family on actual inverse-walk moves and tested node-only variants. With single-piece PDBs, the directly supervised student reduced mean latency from 4.90 to 2.41 ms. The distilled student reached 3.25 ms. The improvement largely disappeared once coupled-piece PDBs were available; the handmade contact scorer remained competitive. [Distillation protocol](student_protocol.md) · [Saved student tables](results/students.npz)

**Larger locked confirmation.** We evaluated single-channel contact-message networks on 1,024 new starts (512 each from six- and seven-turn walks). Validation selected the hand heuristic that counts restored rigid agreement, from five alternatives including total progress, bond repair and an edge-weighted score. Every method used all 276 two-piece PDBs, exact parity and the exact three-turn perimeter. All five variants returned a globally shortest full word on every start.

| Successor ordering inside the identical solver | Mean states expanded | Mean milliseconds per puzzle |
|---|---:|---:|
| Hand-designed rigid repair, selected on validation | 25.76 | 2.280 |
| Frozen 3D-trained single-channel contact GNN | 16.16 | 1.618 |
| 4D-trained single-channel contact GNN | 10.16 | 1.209 |
| 4D-trained full neural contact readout | 9.48 | 1.491 |
| 4D contact messages without neighborhood context | 9.88 | 1.201 |

The 4D single-channel model used **60.6% fewer expansions** (97.5% paired interval 53.3–67.1%) and **47.0% less elapsed time** (39.3–53.5%). The frozen 3D-only model also saved **37.2% of expansions** (27.2–46.8%) and **29.0% of elapsed time** (20.9–36.2%). Both the cheap learned model and the hand heuristic aggregate physical contacts in compiled code; the classical one skips neighborhood context and histogram construction entirely. The 4D compact network was faster on 740 of 1,024 starts, slower on 283 and tied on one; its per-puzzle median was 0.724 ms, compared with 0.801 ms for hand repair. The context-free model still includes **pairwise contact messages** and performed similarly. The results support learning how to value contact configurations; they do not isolate an additional benefit of that neighborhood-context pass. [Locked design](compact_protocol.md) · [Counts, intervals and timing distribution](results/compact_summary.json) · [All 5,120 shortest full words](results/compact_paths.jsonl)

**How strong was the classical choice?** We then ran every one of the five hand orderings on the same 1,024 test puzzles. The edge-weighted formula performed best in hindsight, achieving 12.77 mean expansions and 1.356 ms. In this direct interleaved rerun the 4D compact GNN averaged 10.16 expansions and 1.189 ms. That is **20.5% fewer expansions** (97.5% interval 8.4–31.9%) and **12.3% lower elapsed time** (3.8–20.8%). Every bootstrap replicate also lets the classical comparator take the best whole-cohort score of the five formulas. The 3D-only model needed 16.16 expansions and 1.581 ms; the in-hindsight edge weighting beat it. The 4D-trained result survives this stronger baseline choice. Timing batches differ slightly from the table above. [Audit of all five hand formulas](results/hand_audit_summary.json) · [Every audit solution](results/hand_audit.jsonl)

![Replicated changes in mean optimal 4D search cost](results/optimal_comparison.png)

*The 4D compact network reduces both measured costs under either comparison. The 3D-trained network beats the development-selected repair score. An edge-weighted classical score identified after examining all five on the test suite outperforms the 3D-only network. Bars show paired, stratified 97.5% intervals.*

Timings are single-process CPU elapsed time from input sticker-state decomposition to the returned path. They include model calls, hashing, table queries, sorting and control flow. Training, one-time pattern table/model setup, result serialization and a separate verification BFS are outside the timer. Both implementations use the same upper search ceiling of eight turns. They receive the endpoint independently of its generating walk. Six and seven are generating lengths; actual optimal distances vary. Within timed confirmations, method execution order rotates between cases; three repeated interleaved timings per method and start yield a median per start. We average those medians and use a paired, generating-length-stratified bootstrap on starts. Weights and calibration choices stay fixed within each evaluation.

## Reproduce

From this directory, set `repo` to the absolute path to the arbCube checkout. The experiments reuse its `cubetransfer.zip`, earlier `dimension_transfer` and `graph_transfer` studies, and the sibling `bonds` and `pdb` directories. Run the first contact and compact training procedures in the bonds study before evaluating those frozen checkpoints. The CPU setup uses NumPy and PyTorch, plus a C++17 compiler for the native scorers. All returned paths and failures are reported; all IDA* trials finished on the supplied starts.

```sh
python run.py --root "$repo"
python confirm.py --root "$repo"
python pairs.py --root "$repo"
python contacts.py --root "$repo"
python fit_student.py --root "$repo"
python practical.py --root "$repo"
python compact_search.py --root "$repo"
python hand_audit.py --root "$repo"
python verify.py --root "$repo"
python plot.py
```

[Single-piece design](protocol.md) · [Confirmation design](confirmation_protocol.md) · [Coupled patterns](pair_protocol.md) · [Full contact GNN](contact_protocol.md) · [Timing procedure](practical_protocol.md) · [Compact native GNN](compact_protocol.md)
