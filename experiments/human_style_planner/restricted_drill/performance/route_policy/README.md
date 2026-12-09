# Can a move-tree graph finish a two-face scramble?

Given a full 3×3 cube scrambled on its upper and right faces, return a shortest sequence of legal commands that solves every sticker. Each board is evaluated with four rules for half turns. The main comparison commits to one command at a time, checks for repeated boards, and stops at 24 commands. Every policy can complete an exact suffix within four commands. Success requires that the entire sequence replays and matches an independently stored minimum length.

| Method | Any solve, depths 7–11 (12,600) | Shortest, depths 7–11 | Any solve, depths 12–14 (7,800) | Shortest, depths 12–14 |
|:---|---:|---:|---:|---:|
| Four-Macro Move-Tree Graph Neural Network | 8,898 | 8,644 | 446 | 319 |
| Action-Shared Multilayer Perceptron | 7,918 | 7,616 | 363 | 262 |
| Histogram Gradient Boosting | 7,640 | 7,410 | 311 | 215 |
| Retrained graph with rewired edges | 6,893 | 6,650 | 208 | 144 |
| Classical four-rotation rule | 6,544 | 6,444 | 157 | 141 |
| Classical six-rotation rule | 9,438 | 9,160 | 436 | 320 |
| Iterative Deepening A-Star Search, fixed 240 positions | 10,379 | 10,379 | 393 | 393 |
| Same search, per-case graph lookup allowance | 12,403 | 12,403 | 3,034 | 3,034 |

On the moderate panel the graph gained 8.16 percentage points in shortest-solve rate over the perceptron (95% paired interval 7.23–9.13), 9.79 over boosted trees (8.92–10.69), 15.83 over rewiring (14.81–16.85) and 17.46 over the four-rotation rule (16.38–18.58). We resampled physical boards with their four rules together in 5,000 bootstrap draws. The intervals describe variation across evaluation boards, conditional on this single training seed. The graph’s advantage was specific to choosing one command at a time with four rotations of lookahead. Classical backtracking returned more shortest solutions on both panels. [Paired results and subset analysis](results/comparison.json)

## Training and evaluation

The 100,000 unique board–rule examples cover 81,559 boards sampled from starts and intermediate positions along training routes. Each suffix gives the true remaining cost. Exact bounded search labels the distance after every legal command. The training sampler excludes all 9,782 symmetry orbits represented among the archived validation and evaluation starts. Both evaluation panels had been studied previously. On the 6,604 moderate cases also disjoint from the original first-move training and validation roots under symmetry, the new graph produced 3,606 shortest solutions, the shared perceptron 2,991 and boosted trees 2,812. [Training keys](data/train_keys.npz) · [Split audit](data/audit.json)

At each policy decision the graph observes 240 positions on the four-rotation move tree. Each position carries the corner and edge pattern distances. Messages go from children to legal parents. The shared perceptron sees the same positions in branch order. The rewired graph preserves each level’s degrees and node inputs. The three neural models share the seed, optimizer, 14 epochs, 3,654 updates and checkpoint rule. Their losses are cross-entropy over uniformly weighted shortest actions plus 0.45 times smooth L1 on total command cost for all legal actions. The graph has 30,314 parameters and the perceptron has 39,218. Boosting compared 31 and 95 leaves and two prediction targets on 499,281 legal candidate actions. The selected setting predicts optimal-action membership with 95 leaves. We chose settings by mean validation loss over the original and deeper panels. Only the two graph networks trained on the local Apple GPU. The perceptron, boosted trees and all benchmark scoring ran on CPU. [Architecture](../macro/train_macro.py) · [Settings and device records](weights)

The older first-move graph, evaluated unchanged in the same one-attempt solver, took a shortest first turn 9,971 times but completed only 628 shortest routes on the moderate panel. Route training produced 9,680 shortest first turns and 8,644 shortest complete solutions. Training distribution, losses, checkpoint rule and schedule changed together. The experiment measures the total change. For the deeper panel the six-piece graph in the separate higher-memory experiment is substantially stronger. [Six-piece experiment](../README.md)

The classical four-rotation rule looks at the same 240 projected positions per turn. Six rotations expose 2,184. The backtracking control searches increasing depth bounds with the larger of the two admissible piece distances and the same four-command endgame. The budget counts a pair of component lookups per visited position. In the variable-budget test, each case gets 240 times the graph’s number of recommendations, with a minimum of one lookup pair. Search can consult the endgame at each visited position, while each policy checks it after each committed command. These are feature lookup budgets. They do not measure wall time or equalize all operations.

## Replay or reproduce

Run in this directory with the project Python environment. The example is the first all-half-turns test case for which the graph produced a shortest solution. The command independently checks the returned eight moves on all 54 stickers. [Example output](example.json)

    python coach.py "U' R2 U2 R U R2 U2 R" --grammar both

The full sequence is `R' U2 R2 U' R' U2 R2 U`. On failure the CLI returns a null solution. The result archives include each input scramble, rule, returned solution or failure, and exact reference sequence. [12,600 moderate attempts per method](results/test) · [7,800 harder attempts per method](results/confirmation)

To regenerate the analysis, use Python with NumPy, PyTorch, SciPy, scikit-learn, joblib and threadpoolctl, plus a C++17 compiler. The archived weights and trajectories are sufficient to run inference and recalculate the published intervals. To refit, select an available graph device such as `mps`, `cuda` or `cpu`.

    python make_data.py --drill ../.. --out rebuilt/data
    python train.py --kind graph --device mps --data rebuilt/data --macro ../macro --out rebuilt/weights
    python train.py --kind rewired --device mps --data rebuilt/data --macro ../macro --out rebuilt/weights
    python train.py --kind shared --device cpu --data rebuilt/data --macro ../macro --out rebuilt/weights
    python boost.py --data rebuilt/data --macro ../macro --out rebuilt/weights
    for method in graph rewired shared boost classical deeper old_graph old_shared old_boost; do
        python benchmark.py --drill ../.. --weights rebuilt/weights --out rebuilt/results --method "$method"
    done
    python search_control.py --drill ../.. --out rebuilt/results
    python assess.py rebuilt/results

To run only the summary on a copy of the archived per-board outputs, copy the results directory and pass its path to assess.py.
