# Which move sequences make useful last-layer actions?

A repeated sequence can save a solver a decision. A last-layer solver needs an additional property. The sequence must put every sticker in the first two layers (F2L) back in place when it finishes. We tested whether compression discovers this property and whether frequently demonstrated algorithms produce shorter paths than other algorithms that also satisfy it.

**Data.** We took the first 200 complete trajectories from each of the ten original training shards, then evaluated on the first 1,000 trajectories from the original validation shard, number 99. PyCuber generated these CFOP demonstrations. Each raw trajectory and its 18-face-turn normalization was replayed to solved. These are deterministic convenience samples from one generator. [Dataset creator](https://github.com/antbob/qub3rt) · [Original split code](https://github.com/antbob/qub3rt/blob/master/model.py)

## Compression and preservation measure different properties

We trained byte-pair encoding (BPE) on complete training solutions. Each face turn occupied a single input symbol. A token could combine any consecutive turns within a solution. For every learned multistep token, we composed its sticker permutation and checked whether it fixed every F2L sticker position and changed at least one last-layer position. The same frozen vocabulary encoded the held-out trajectories, which averaged 61.655 face turns.

| Learned multistep tokens | Held-out decisions per solve | F2L-preserving token types | F2L-preserving uses / all held-out multistep uses |
|---:|---:|---:|---:|
| 8 | 51.65 | 0 / 8 | 0 / 7,597 |
| 32 | 38.46 | 0 / 32 | 0 / 19,212 |
| 128 | 27.55 | 0 / 128 | 0 / 18,983 |
| 512 | 19.22 | 13 / 512 | 165 / 16,257 |

At 512 merges, BPE saved 69% of decisions and discovered the six-turn algorithm `R U B U' B' R'`. Only 1.0% of held-out multistep uses had the required permutation property. A token that temporarily breaks F2L can still be valuable earlier in a whole-cube solve.

## What frequency buys after enforcing preservation

We extracted consecutive pairs of states with solved F2L from the same 2,000 training trajectories. Grouping their intervening words by net sticker permutation yielded 7,636 nonidentity occurrences and 251 distinct effects. We reserved the three upper-face turns and selected eight additional inverse pairs by combined frequency. The most frequent spelling in the better-represented direction supplied the algorithm, and reversing its turns supplied the inverse. These 19 actions reach every one of the 62,208 legal fixed-center last-layer states.

For comparison, we sampled 12 other libraries with different seeds. Each drew eight inverse pairs without replacement from other observed F2L-preserving effects. All retained the same three upper-face turns. Seven of the eight pairs matched the corresponding reference algorithm’s face-turn length exactly in every draw. One seven-turn pair replaced a six-turn pair because only one eligible six-turn alternative remained. Each alternative therefore had two additional primitive turns across its 19 actions. We tested all states for each library and all 1,980 held-out non-upper-face milestone segments for overlap in permutation effect.

| Metric | Frequency-selected library | 12 alternative libraries, median (range) |
|---|---:|---:|
| Last-layer states reachable | 62,208 | 62,208 (all 12) |
| Mean minimum macros | 4.161 | 4.163 (4.111–4.220) |
| Maximum minimum macros | 5 | 5–6 (range) |
| Mean minimum additive face turns | 23.456 | 23.146 (22.926–24.454) |
| Held-out non-upper-face segments captured | 300 / 1,980 (15.2%) | 135 / 1,980 (6.8%), range 69–189 |

Frequency selected more effects used by the same generator on unseen trajectories. Its mean shortest path landed inside the alternative libraries’ range under both cost functions. The controls all come from valid demonstrated algorithms and explicitly exclude the selected pairs. The range describes these 12 draws.

The three upper-face turns alone reach four states. Adding the first ranked inverse pair reaches 20,736. The second pair leaves the count at 20,736. The third reaches all 62,208, with a diameter of eight macro actions. The remaining five pairs reduce that diameter to five. [Library and prefix results](results/macro_library.json)

**Cost convention.** One search minimizes the number of macros. A second search minimizes the sum of the component algorithms’ face-turn lengths. A half turn costs one, and we count every turn across joins without cancellation. The weighted figure describes minimum cost using this action library and this spelling convention. We verified the Bellman equations for both distance functions on every reachable state.

**Exact lookup baseline.** Once the graph is enumerated, one byte per state can store an action leading to a child at distance one less. Following this policy from each of the 62,208 states solved every case in a simulator replay, averaging 4.161 macros and 28.94 face turns. The actions occupy 62,208 bytes. State indexing and permutation data take additional space. Its deterministic tie-break chooses the first macro-optimal child. A planner minimizing additive face turns instead averages 23.46.

Run `build_graph.py` followed by `library_ablation.py` from this folder using the project environment. Both accept `--raw-dir` for an alternate dataset location. [Per-seed paths, cost distributions and held-out counts](results/library_ablation.json)
