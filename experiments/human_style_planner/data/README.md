# Full-solve training data

The prepared `.npz` tensors and `.jsonl.gz` trajectories work offline. Every input starts scrambled. Running the complete stored sequence restores six uniformly colored faces. The final player-facing orientation may differ from the initial orientation.

| Human split | Recorded solves | Distinct athlete keys | State-action examples |
|---|---:|---:|---:|
| Training | 4,505 | 273 | 283,146 |
| Validation | 1,453 | 32 | 94,296 |
| Test | 1,764 | 65 | 108,566 |
| Independent human-style judge | 2,367 | 48 | 146,612 |

The human trajectories span 9,848 distinct scrambles up to color-consistent whole-cube rotation. One scramble can have several human solutions. The 6,500 synthetic training scrambles provide an additional 435,001 examples. The system benchmark contains 240 other published World Cube Association scrambles from 240 competitions. Both human and synthetic starting states are disjoint from the benchmark, even after any of the 24 proper cube rotations. The synthetic training and benchmark competitions are disjoint.

## Data and attribution

Cubalyze's August 31, 2026 snapshot republishes attributed reconstructions from reco.nz and CubeRoot. Its 49 version-pinned data files cover 14,565 solves across several events. We considered the 12,076 records tagged as 3×3 and CFOP. We replayed the original starting scramble and full reconstructed moves in one continuous frame and required the physically solved endpoint. The resulting release includes 9,753 reco.nz and 336 CubeRoot records. Each record retains a link to its original page, a solver credit and a reconstructor credit. Some source records describe practice or one-handed solves. These recordings favor documented and often fast performances. [Cubalyze data attribution](https://github.com/Doritozz05/Cubalyze/blob/2c6fa215eec8eb13459e922d27029d3b05e55a5b/DATA_SOURCES.md) · [reco.nz](https://reco.nz/about) · [CubeRoot](https://cuberoot.me/recon)

Competition metadata, scrambles, and personal bests are based on competition results owned and maintained by the World Cube Association, published at the WCA results export as of December 8, 2026 in California. The UTC export timestamp was December 9, 2026 at 00:30:13. All-time 3×3 personal-best averages supply the skill indicator, which can reflect competition performances after a given reconstruction. Athlete names with a unique identity match receive their WCA ID. Unresolved display names are pooled by normalized name and their skill label is `-1`. Reconstructions and any of their alternative views stay in one split. [World Cube Association results export](https://www.worldcubeassociation.org/export/results)

## Representation

| Array in each `.npz` | Meaning |
|---|---|
| `state` | Pre-move color for each of 54 sticker slots. Faces appear in URFDLB order and slots use standard row-major facelet order. Colors 0–5 correspond to URFDLB in the initial solved frame. A viewing rotation changes center positions in the observation. |
| `move` | Labels 0–17 are face turns in URFDLB order. Labels 18–26 are x, y and z whole-cube rotations. Each family uses clockwise, half and counterclockwise in that order. |
| `stage` | 0 cross (including inspection or an extended cross), 1–4 ordered first-two-layer pairs, 5 last-layer orientation, 6 last-layer permutation including final top-face alignment. |
| `stage_origin` | 0 explicit source stage, 1 stage inferred from the order of named color pairs or a combined pair annotation, 2 physical stage inference constrained by neighboring explicit annotations, 3 the synthetic solver's stage partition. |
| `action_origin` | 0 direct face turn, 1 explicit source rotation, 2 face component of a wide or slice move, 3 viewing-rotation component of that expansion. Use 1 for observed rotations. |
| `remaining` | Actions left on the recorded solution, including the current action. |
| `solve_id` | Zero-based index in the accompanying full-trajectory JSON lines file. |
| `split` | Training 0, validation 1, test 2, independent judge 3. Synthetic examples use training only. |
| `sub8` | 1 for an official 3×3 personal-best average below 8.00 seconds, 0 for a known average at or above 8.00 seconds, −1 for unavailable skill or a synthetic solve. |

The seven stage labels make named CFOP subgoals comparable. Some humans insert an edge–corner pair while solving the cross, combine two pair insertions, or solve last-layer orientation and permutation together. An extended cross is labeled cross. A joint pair insertion is assigned to its first named pair. When a source combines or omits a stage, an inferred label uses cross edges, completed pairs and an oriented top layer, bounded by neighboring annotations. Of 632,620 human examples, 589,257 have a direct stage annotation, 13,605 use pair order or a combined pair annotation, and 29,758 use physical inference. See `data_audit.json` and `human_counts.json` for action counts, exclusion counts, skill availability and validation.

`human_trajectories.jsonl.gz` retains source identity, named metadata, original viewing-rotation count and full start and solution. `synthetic_trajectories.jsonl.gz` links each generated example to its WCA scramble. `wca_benchmark.jsonl` includes the source competition, round, scramble group and scramble number for every test. The number of original source rotation tokens is distinct from the rotations introduced to express wide and slice moves using the 27 supported actions.

## PyTorch Geometric

```python
from torch_geometric.loader import DataLoader
from data.pyg_dataset import CubeTrajectoryDataset

train = CubeTrajectoryDataset("data", source="human", split="train")
batch = next(iter(DataLoader(train, batch_size=32, shuffle=True)))
print(batch.x.shape, batch.edge_index.shape, batch.y.shape)
# [1728, 60], [2, 6912], [32]
```

`CubeTrajectoryDataset` is a PyTorch Geometric `InMemoryDataset`. Each node has a six-way color encoding and a 54-way slot encoding. The graph has 144 directed edges joining neighboring stickers on each face and 72 directed edges joining stickers of the same physical cubie. Edge type 0 is face adjacency and type 1 is cubie membership. The backing data store shares repeated topology and slot features across all state graphs. All labels are available on the returned `Data` object.

## Rebuilding

The following commands use the Python environment with NumPy and the vendored JavaScript solver from the project. PyTorch and PyTorch Geometric are needed only for the graph dataset wrapper. Use the WCA snapshot identified in `public_source_manifest.json` for matching output. The small `archive_identity_and_scrambles.jsonl.gz` ledger holds the already verified source identities and scramble moves used for the name mapping and exclusion of known starts. All inputs and outputs can remain within a local directory.

```sh
python data/fetch_human_source.py raw/cubalyze
python data/select_wca.py raw/wca.tsv.zip data/archive_identity_and_scrambles.jsonl.gz data
node data/generate_synthetic.cjs data/wca_pretraining.jsonl data/wca_pretraining_stages.jsonl
python data/build_synthetic.py data/wca_pretraining_stages.jsonl data
python data/build_human.py raw/cubalyze raw/wca.tsv.zip data/archive_identity_and_scrambles.jsonl.gz data
python data/audit_data.py data
```

Athlete splits use the SHA-256 digest of `cs224w-cfop-v1|` followed by the athlete key. The first eight digest bytes, read as a big-endian integer modulo 100, allocate ranges 0–64 to training, 65–74 to validation, 75–86 to test and 87–99 to the independent judge. When a starting position occurs in multiple splits, test has first priority, followed by judge, validation and training. The build retains at most one trace per athlete and starting-state symmetry class. The audit independently replays every stored action, checks all labels and goal states, and verifies fold overlap.
