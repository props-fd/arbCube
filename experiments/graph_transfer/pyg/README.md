# Sparse PyTorch Geometric sticker-copy layer

We loaded the query and key networks learned from 768 observed 3D transitions into a PyTorch Geometric `MessagePassing` layer. For a proposed turn, a directed edge connects a possible previous sticker location to a destination. The inputs give signed coordinates in the turning plane and observed sticker colors. The simulator supplies the turned layer and the candidate groups that agree on every stationary coordinate. It withholds the identity of the sender within each group.

This excerpt is the scoring and aggregation calculation from the runnable layer. Each destination normalizes the scores of its incoming edges. The message is the sender's observed color distribution, scaled by that edge's learned probability. [Complete PyG implementation](copy_conv.py)

```python
source, destination = edge_index
queries = self.query(coords / 3)
keys = self.key(coords / 3)
score = (queries[destination] * keys[source]).sum(-1) / queries.size(-1) ** 0.5
weights = softmax(score, destination, num_nodes=len(coords))
out = self.propagate(
    edge_index, x=colors, weight=weights, size=(len(coords), len(coords))
)
```

The PyG layer runs on the entire sticker graph for an action, with self-loops for stationary stickers. We compared every candidate edge against the dense attention implementation from training. Across all three dimensions, the greatest absolute difference in a probability was 1.20 × 10⁻⁷. The highest-probability sender agreed with the simulator at every destination, including those on the active layer. Each full action was a verified permutation. [Detailed checks and pinned checkpoint digest](results/check.json)

| Puzzle | Graphs checked | Candidate edges scored across all graphs | Correct active-layer senders | Exact full-move permutations |
|---|---:|---:|---:|---:|
| 3D | 12 | 3,096 | 252 / 252 | 12 / 12 |
| 4D | 48 | 46,656 | 3,888 / 3,888 | 48 / 48 |
| 5D | 120 | 421,200 | 35,640 / 35,640 | 120 / 120 |

Across dimensions, the candidate graph decomposes into copies of the same two types of canonical active group, with nine or twelve stickers per group. This verification establishes that sparse graph propagation implements the fitted local rule in each dimension. The shared block construction supplies a geometric prior. The companion routing experiment quantifies how training changes the result and uses the recovered permutations in full-puzzle search. [3D-trained weights](../routing/results/copy_graph.pt) · [Full solution sequences](../routing/results/paths.jsonl)

Run from the arbCube repository root after installing CPU PyTorch, NumPy and PyTorch Geometric. The recorded versions appear in the results JSON. Set the shell variable `study` to the directory that contains `pyg` and `routing`.

```sh
python "$study/pyg/check.py" --study experiments/dimension_transfer --archive cubetransfer.zip
```
