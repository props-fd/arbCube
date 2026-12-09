"""Compare CFOP milestone libraries with matched random algorithms and audit train-only BPE.

The caller needs the root environment (tokenizers) and the state cache from build_graph.py.
"""

import argparse
import json
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path

import numpy as np
from build_graph import (
    F2L_STICKERS,
    HERE,
    IDENTITY,
    ROOT,
    SHARDS,
    SOLVED,
    inverse,
    iter_solves,
    mine,
    sim,
    solve_segments,
    verify,
)
from data.parse_cfop import FACE_TURNS
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer

UP = ["U", "U'", "U2"]
SEEDS = [7, 11, 19, 31, 47, 61, 79, 97, 113, 137, 157, 179]


def key(algorithm):
    return sim.alg_perm(algorithm, 3).astype(np.uint8).tobytes()


def random_library(observed, reference, seed):
    """Use one representative per pair; exclude reference pairs and self-inverse algorithms.

    Select exact length matches whenever available. When supply falls short,
    select a closest remaining length and randomly break ties.
    """
    rng = np.random.default_rng(seed)
    excluded = {key(name) for name in reference}
    groups = defaultdict(list)
    for perm in sorted(observed):
        inv = inverse(perm)
        if perm != inv and perm not in excluded and inv not in excluded:
            groups[min(perm, inv)].append(perm)
    pool = []
    for pair in groups.values():
        perm = max(pair, key=lambda p: sum(observed[p].values()))
        spelling = min(observed[perm], key=lambda s: (-observed[perm][s], len(s), s))
        pool.append(" ".join(spelling))
    targets = [len(reference[i].split()) for i in range(3, len(reference), 2)]
    # Allocate scarce target lengths first.
    order = sorted(range(len(targets)), key=lambda i: sum(len(a.split()) == targets[i] for a in pool))
    selected = [None] * len(targets)
    for i in order:
        diff = np.array([abs(len(alg.split()) - targets[i]) for alg in pool])
        idx = rng.choice(np.flatnonzero(diff == diff.min()))
        selected[i] = pool.pop(idx)
    names = list(UP)
    for alg in selected:
        names.extend([alg, " ".join(sim.invert_alg(alg))])
    return names


def adjacency(names, states, ids):
    """Reindex each alternative in the same 62,208-state universe as the reference."""
    children = np.empty((len(states), len(names)), dtype=np.int32)
    for m, name in enumerate(names):
        next_states = states[:, sim.alg_perm(name, 3)].copy(order="C")
        children[:, m] = np.fromiter((ids[s.tobytes()] for s in next_states), dtype=np.int32)
    return children


def shortest_cost(children, costs):
    """Integer-cost Dijkstra using distance buckets; unreachable states retain -1."""
    n = len(children)
    inf = np.iinfo(np.int32).max
    best = np.full(n, inf, dtype=np.int32)
    best[0] = 0
    buckets = defaultdict(list, {0: [np.array([0])]})
    groups = [(int(w), np.flatnonzero(costs == w)) for w in np.unique(costs)]
    while buckets:
        d = min(buckets)
        src = np.unique(np.concatenate(buckets.pop(d)))
        src = src[best[src] == d]
        if not len(src):
            continue
        for weight, actions in groups:
            dst = np.unique(children[np.ix_(src, actions)])
            dst = dst[d + weight < best[dst]]
            if len(dst):
                best[dst] = d + weight
                buckets[d + weight].append(dst)
    best[best == inf] = -1
    reachable = best >= 0
    if not reachable[children[reachable]].all():
        raise AssertionError("Reachable component is not closed")
    non_goal = reachable & (best > 0)
    if not np.array_equal(best[non_goal], (costs + best[children[non_goal]]).min(axis=1)):
        raise AssertionError("Weighted distances violate their Bellman equations")
    return best


def summarize_dist(distance):
    reachable = distance[distance >= 0]
    return {
        "mean": float(reachable.mean()),
        "median": float(np.median(reachable)),
        "max": int(reachable.max()),
        "histogram": np.bincount(reachable).tolist(),
    }


def library_metrics(names, children, heldout):
    costs = np.array([len(alg.split()) for alg in names])
    count = shortest_cost(children, np.ones(len(costs), dtype=int))
    length = shortest_cost(children, costs)
    if not np.array_equal(count < 0, length < 0):
        raise AssertionError("Reachability differs by cost")
    return {
        "actions": names,
        "face_turn_lengths": costs.tolist(),
        "reachable": int((count >= 0).sum()),
        "macro_cost": summarize_dist(count),
        "face_turn_cost": summarize_dist(length),
        "heldout_segment_occurrences_covered": sum(heldout[key(alg)] for alg in names),
        "heldout_non_U_segment_occurrences_covered": sum(
            heldout[key(alg)] for alg in names if alg not in UP
        ),
    }


def oracle(graph, names):
    """Follow an exact-distance descent, then verify all returned words using primitive turns."""
    children, distance, states = [graph[k] for k in ("children", "distance", "states")]
    best = distance[children].argmin(axis=1)
    cur = np.arange(len(states))
    replays = states.copy()
    htm = np.zeros(len(cur), dtype=np.int32)
    decisions = np.zeros_like(htm)
    for _ in range(int(distance.max())):
        active = cur != 0
        actions = best[cur].copy()
        for a, name in enumerate(names):
            ids = np.flatnonzero(active & (actions == a))
            if len(ids) == 0:
                continue
            dest = children[cur[ids], a]
            if not (distance[dest] + 1 == distance[cur[ids]]).all():
                raise AssertionError("Oracle did not descend by one macro")
            replays[ids] = sim.apply_alg(replays[ids], name)
            cur[ids] = dest
            htm[ids] += len(name.split())
            decisions[ids] += 1
    if cur.any() or not (replays == SOLVED).all() or not np.array_equal(decisions, distance):
        raise AssertionError("Oracle solution failed primitive replay or optimality")
    return {
        "replayed_solves": len(cur),
        "macro_policy_table_entries": len(cur),
        "uint8_policy_bytes": int(best.astype(np.uint8).nbytes),
        "mean_macros": float(decisions.mean()),
        "mean_unreduced_face_turns": float(htm.mean()),
        "tie_break": "First minimum-distance child in the fixed action order.",
    }


def bpe_audit(train, heldout):
    """Fit a BPE vocabulary only on training trajectories and audit geometry on held-out uses."""
    encode = {move: chr(0xE000 + i) for i, move in enumerate(FACE_TURNS)}
    decode = {v: k for k, v in encode.items()}
    fit = ["".join(encode[m] for m in row) for row in train]
    test = ["".join(encode[m] for m in row) for row in heldout]
    learner = Tokenizer(BPE())
    learner.train_from_iterator(
        fit,
        BpeTrainer(
            vocab_size=18 + 512, min_frequency=2, initial_alphabet=list(decode), show_progress=False
        ),
    )
    model = json.loads(learner.to_str())["model"]
    result = []
    for budget in (8, 32, 128, 512):
        merges = list(map(tuple, model["merges"][:budget]))
        words = set(decode) | {a + b for a, b in merges}
        tok = Tokenizer(
            BPE(
                vocab={w: model["vocab"][w] for w in sorted(words, key=model["vocab"].get)},
                merges=merges,
            )
        )
        seen = Counter(w for row in tok.encode_batch(test) for w in row.tokens)
        multi = {w for w in words if len(w) > 1}
        preserving = []
        for word in sorted(multi):
            perm = sim.alg_perm([decode[c] for c in word], 3)
            if np.array_equal(perm[F2L_STICKERS], IDENTITY[F2L_STICKERS]) and not np.array_equal(
                perm, IDENTITY
            ):
                preserving.append(word)
        n_multi_uses = sum(seen[w] for w in multi)
        result.append(
            {
                "merges": len(merges),
                "total_tokens": len(words),
                "heldout_decisions": sum(seen.values()),
                "heldout_face_turns": sum(map(len, test)),
                "mean_decisions": sum(seen.values()) / len(test),
                "multi_token_types": len(multi),
                "nonidentity_F2L_preserving_types": len(preserving),
                "heldout_multi_token_uses": n_multi_uses,
                "heldout_F2L_preserving_multi_uses": sum(seen[w] for w in preserving),
                "F2L_preserving_example": " ".join(
                    decode[c] for c in max(preserving, key=seen.__getitem__)
                )
                if preserving
                else None,
            }
        )
    return result


def run(raw_dir, ntrain, ntest):
    g = np.load(HERE / "cache/graph.npz")
    states = g["states"]
    reference = g["names"].tolist()
    ids = {s.tobytes(): i for i, s in enumerate(states)}
    observed, _ = mine(raw_dir, ntrain)
    train = [s.moves for s in iter_solves(raw_dir, shards=SHARDS, limit_per_shard=ntrain)]
    test, heldout = [], Counter()
    for solve in iter_solves(raw_dir, shards={99}, limit_per_shard=ntest):
        if not all(verify(solve)):
            raise ValueError(f"Invalid held-out demonstration {solve.solve_id}")
        test.append(solve.moves)
        heldout.update(k for k, w in solve_segments(solve))
    if len(test) != ntest:
        raise ValueError("Incomplete validation shard")
    shard = next(raw_dir.rglob("training.99"))
    report = {
        "heldout": {
            "shard": shard.name,
            "source_sha256": sha256(shard.read_bytes()).hexdigest(),
            "split": f"First {ntest} complete solves of the original validation shard 99",
            "solves": len(test),
            "segments": sum(heldout.values()),
            "non_U_segments": sum(heldout.values()) - sum(heldout[key(a)] for a in UP),
        },
        "train_solves": len(train),
        "reference": library_metrics(reference, g["children"], heldout),
        "random_libraries": [],
        "table_lookup": oracle(g, reference),
        "bpe": bpe_audit(train, test),
    }
    if report["reference"]["macro_cost"]["histogram"] != np.bincount(g["distance"]).tolist():
        raise AssertionError("Independent shortest-path algorithms disagree")
    for seed in SEEDS:
        names = random_library(observed, reference, seed)
        children = adjacency(names, states, ids)
        result = library_metrics(names, children, heldout)
        result["seed"] = seed
        result["max_absolute_face_turn_length_difference"] = max(
            abs(a - b)
            for a, b in zip(result["face_turn_lengths"], report["reference"]["face_turn_lengths"])
        )
        report["random_libraries"].append(result)
    dest = HERE / "results/library_ablation.json"
    dest.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"Finished {len(SEEDS)} random libraries, four BPE vocabularies and exhaustive oracle audit: {dest}"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-dir", type=Path, default=ROOT / "data/raw/cfop-v1")
    p.add_argument("--per-shard", type=int, default=200)
    p.add_argument("--heldout", type=int, default=1000)
    args = p.parse_args()
    run(args.raw_dir, args.per_shard, args.heldout)
