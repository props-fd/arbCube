# Three-dimensional training at archive scale

The ten three-dimensional training shards contribute one labeled decision from each complete solving trajectory. One independently uniform draw selects a position in the expanded quarter-turn sequence of each trajectory. Identical draw positions are used at all four side lengths. Each sampled state is obtained by undoing the suffix from solved. At native side three, undoing the *entire* trajectory must give its exact original archived sticker state. This checks face, color, and rotation conventions on every training trajectory. A separate forward-scatter simulator replays 128 selected suffixes per side to check the sampled states. At sides two, four, and five these are legal reconstructions on the new puzzle from ordinary-cube words. The archive supplies native demonstrations for only the standard side-three puzzle.

The study designates shards 0 through 9 for training and leaves shard 99 out. The project's loader records the upstream role of shard 99 as unverified. [Training-shard counts, checksums and position-sampling details](source/corpus.json)

Three seeds (11, 29, 47) each fit the same graph scorer on each size. Four passes through all demonstrated decisions use Adam, batch size 256 and learning rate 0.005. Six further passes use 16,384 distinct simulated all-layer three-dimensional training puzzles mixed with a fixed random subset of 4,096 of the demonstrated decisions, with the same batch size and a fresh Adam optimizer at learning rate 0.004. Simulated endpoints are checked against all selected demonstration-state hashes. A new optimizer starts the four-dimensional training stage for both arms. Seed, data and optimizer schedules are fixed before evaluation.

From the parent experiment directory, reproduce all source weights with the existing NumPy, CPU PyTorch and C++17 setup.

```sh
python scaled/source_train.py --data ../../data/raw/cfop-v1/dataset
```

The four per-side provenance JSON files record unique selected states, verification counts and checksums of simulated endpoints. The original sampled positions depend only on the archived words and the stored random seed. A digest of those positions is stored for an independent check.
