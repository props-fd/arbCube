"""Check sparse edge probabilities and recovered permutations for every supported move."""

import argparse
import hashlib
import json
import sys
from functools import cache
from pathlib import Path

import numpy as np
import torch
import torch_geometric
from torch.nn.functional import one_hot

from copy_conv import StickerCopyConv, action_graph

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "routing"))
from run import CopyGraph, blocks, descriptors


@torch.inference_mode()
def check(study, archive, weights):
    sys.path.insert(0, str(study.resolve() / "solutions"))
    from puzzle import load_engine

    torch.set_num_threads(1)
    dense = CopyGraph().eval()
    dense.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    sparse = StickerCopyConv(dense).eval()
    Cube = load_engine(archive)
    results = {
        "torch": str(torch.__version__),
        "torch_geometric": torch_geometric.__version__,
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
        "dimensions": {},
    }
    rng = np.random.default_rng(63012)
    for d in (3, 4, 5):
        cube = Cube("3" * d)
        n = len(cube.pos)
        counts = {
            "stickers": n,
            "actions": cube.M,
            "exact_actions": 0,
            "candidate_edges": 0,
            "active_edges": 0,
            "best_sender_correct": 0,
            "active_senders_correct": 0,
            "soft_color_argmax_checks": 0,
            "max_probability_error": 0.0,
            "max_color_distribution_error": 0.0,
        }
        canonicals = set()
        states, _ = cube.walks(cube.M, 20, rng)
        features = one_hot(
            torch.from_numpy(states[:, -1]).long(), num_classes=d * 2
        ).float()
        assert len(features) == cube.M

        @cache
        def dense_attention(canonical):
            return dense(canonical)

        for a in range(cube.M):
            coords, edges, groups = action_graph(cube, a, blocks, descriptors)
            color_dist, alpha = sparse(coords, features[a], edges)
            expected_dist = features[a].clone()
            senders = torch.arange(n)
            offset = 0
            for ids, coordinates in groups:
                canonicals.add(coordinates)
                k = len(ids)
                expected = dense_attention(coordinates)
                actual = alpha[offset : offset + k * k].reshape(k, k)
                offset += k * k
                torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
                assert torch.equal(actual.argmax(-1), expected.argmax(-1))
                counts["max_probability_error"] = max(
                    counts["max_probability_error"],
                    (actual - expected).abs().max().item(),
                )
                expected_dist[ids] = expected @ features[a, ids]
                senders[ids] = ids[actual.argmax(-1)]
            assert torch.all(alpha[offset:] == 1)
            torch.testing.assert_close(color_dist, expected_dist, atol=2e-5, rtol=2e-5)
            counts["max_color_distribution_error"] = max(
                counts["max_color_distribution_error"],
                (color_dist - expected_dist).abs().max().item(),
            )
            actual_gather = senders.numpy()
            assert np.array_equal(actual_gather, cube.gather[a])
            assert len(np.unique(actual_gather)) == n
            expected_colors = (
                features[a]
                .index_select(0, torch.as_tensor(cube.gather[a], dtype=torch.long))
                .argmax(-1)
            )
            assert torch.equal(color_dist.argmax(-1), expected_colors)
            counts["candidate_edges"] += edges.shape[1]
            counts["active_edges"] += offset
            counts["best_sender_correct"] += n
            counts["active_senders_correct"] += sum(len(ids) for ids, _ in groups)
            counts["soft_color_argmax_checks"] += n
            counts["exact_actions"] += 1
        counts["distinct_canonical_blocks"] = len(canonicals)
        counts["canonical_block_sizes"] = sorted({len(c) for c in canonicals})
        results["dimensions"][d] = counts
        print(d, counts, flush=True)
    return results


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study", type=Path, required=True)
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument(
        "--weights", type=Path, default=HERE.parent / "routing/results/copy_graph.pt"
    )
    args = ap.parse_args()
    out = check(args.study, args.archive, args.weights)
    output = HERE / "results/check.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(out, indent=2) + "\n")
