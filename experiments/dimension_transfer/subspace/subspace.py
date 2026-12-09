"""Compare frozen policies on exact-distance matched embedded and coupled 3^4 positions."""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys
import time
import zipfile

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ARCHIVE_SHA = "5bb89a55cfcc1133c61c997a8b1f2d197657c38f4cc08b3b7414174706f683bf"
WEIGHTS = "cubetransfer/out_slot/gnn_333.pt"
SEED = 748931
AXES = "XYZW"
DISTS = (4, 6, 8)
WIDTHS = (4, 16)
CAP_SLACK = 2


class StickerPolicy(torch.nn.Module):
    """One logit per sticker returned to its solved facet by the successor."""

    def forward(self, graph, s):
        return None, (s[:, None, :] == graph.solved[graph.P]).sum(-1).float(), None


def name(move):
    """The arrow indicates which signed axis the positive first plane axis maps to."""
    i, j, direction = move["plane"]
    return (
        f"{AXES[move['axis']]}{'+' if move['layer'] > 0 else '-'}"
        f"[{AXES[i]}>{'+' if direction > 0 else '-'}{AXES[j]}]"
    )


def witnesses(cube, state):
    """Per coordinate: a sticker of that axis's home color on the wrong facet."""
    out = []
    for axis in range(4):
        misplaced = np.flatnonzero((state // 2 == axis) & (state != cube.solved))
        out.append(None if not len(misplaced) else int(misplaced[0]))
    return out


def digest(s):
    return hashlib.sha256(s.astype(np.uint8).tobytes()).hexdigest()


def expand(states, gather):
    """Generate every one-turn neighbor of a batch using unrestricted puzzle moves."""
    return np.ascontiguousarray(states[:, gather].reshape(-1, states.shape[-1]))


class DistanceCertificate:
    """For even K<=8, rule out all smaller lengths by joining two balls of radius <=3."""

    def __init__(self, cube):
        counts = np.bincount(cube.slot_of)
        pieces = np.flatnonzero(counts == 2)
        colors = {tuple(sorted(cube.solved[cube.slot_of == p])) for p in pieces}
        assert len(colors) == len(pieces) == 24
        for p in cube.slot_perm:
            # Exactly one 4-cycle on distinctly colored two-sticker pieces: odd.
            moved = pieces[p[pieces] != pieces]
            assert len(moved) == 4 and set(p[moved]) == set(moved)
            assert not np.any(p[p[moved]] == moved)
        self.gather = cube.gather
        self.dist = {cube.solved.astype(np.uint8).tobytes(): 0}
        frontier = [next(iter(self.dist))]
        self.layer_sizes = [1]
        for depth in range(1, 4):
            nxt = []
            for start in range(0, len(frontier), 128):
                batch = np.frombuffer(b"".join(frontier[start : start + 128]), np.uint8).reshape(
                    -1, len(cube.solved)
                )
                for state in expand(batch, self.gather):
                    key = state.tobytes()
                    if key not in self.dist:
                        self.dist[key] = depth
                        nxt.append(key)
            frontier = nxt
            self.layer_sizes.append(len(nxt))

    def exact(self, state, walk):
        """A path of even length walk is given; search only lengths at most walk-2."""
        best = walk
        prev = state.astype(np.uint8)[None]
        for depth in range(max(0, walk - 2 - 3) + 1):
            # Any shorter path (necessarily even) crosses the three-ball seen here.
            for s in prev:
                known = self.dist.get(s.tobytes())
                if known is not None:
                    best = min(best, depth + known)
            if depth < max(0, walk - 2 - 3):
                prev = expand(prev, self.gather)
        assert best % 2 == 0
        return best


def sample(cube, oracle, depth, kind, total, embedded, seen):
    rng = np.random.default_rng([SEED, depth, int(kind == "coupled")])
    counts = Counter()
    rows = []
    subset = embedded if kind == "embedded" else np.ones(cube.M, bool)
    while len(rows) < total:
        counts["drawn"] += 1
        state = cube.solved.copy()
        path = []
        last = cube.M
        for _ in range(depth):
            last = int(rng.choice(np.flatnonzero(subset & cube.allowed[last])))
            state = state[cube.gather[last]]
            path.append(last)
        witness = witnesses(cube, state)
        if kind == "coupled" and any(w is None for w in witness):
            counts["uncertified"] += 1
            continue
        if kind == "embedded" and witness[3] is not None:
            raise AssertionError("Embedded move displaced a W sticker")
        key = digest(state)
        if key in seen:
            counts["duplicate"] += 1
            continue
        if oracle.exact(state, depth) != depth:
            counts["shorter"] += 1
            continue
        seen.add(key)
        rows.append((state, path, witness))
    return rows, dict(counts)


def verify_embedding(cube, cube3, mask):
    """Restrict the W=0 cross-section and compare every allowed turn to the native 3D simulator."""
    central = np.flatnonzero(cube.pos[:, 3] == 0)
    assert np.array_equal(cube.pos[central, :3], cube3.pos)
    native = {(m["axis"], m["layer"], m["R"].tobytes()): i for i, m in enumerate(cube3.moves)}
    assert len(native) == mask.sum() == 12
    for action in np.flatnonzero(mask):
        m = cube.moves[action]
        a3 = native[(m["axis"], m["layer"], m["R"][:3, :3].tobytes())]
        assert np.array_equal(cube.gather[action, central], central[cube3.gather[a3]])


def replay(cube, state, path):
    """Check with destination writes, independently of beam search's gather replay."""
    s = state.copy()
    for m in path:
        s[cube.perm[m]] = s.copy()
    return s


def experiment(archive, out, total):
    if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Unexpected cubetransfer.zip")
    sys.path.insert(0, str(archive.resolve() / "cubetransfer"))
    from cube import Cube
    from gnn import GNN, Graph
    from run import beam_search

    torch.set_num_threads(1)
    cube = Cube("3333")
    graph = Graph(cube, "cpu")
    embeds = np.array([3 not in (m["axis"], *m["plane"][:2]) for m in cube.moves])
    verify_embedding(cube, Cube("333"), embeds)
    labels = [name(m) for m in cube.moves]
    assert len(set(labels)) == len(labels) == 48
    cert = DistanceCertificate(cube)
    with zipfile.ZipFile(archive) as z:
        blob = z.read(WEIGHTS)
    learned = GNN()
    learned.add_puzzle("333")
    learned.load_state_dict(torch.load(io.BytesIO(blob), weights_only=True, map_location="cpu"))
    torch.manual_seed(SEED)
    random = GNN()
    random.add_puzzle("333")
    models = {"gnn": learned.eval(), "stickers": StickerPolicy(), "random": random.eval()}
    info = {
        "seed": SEED,
        "per_cell": total,
        "widths": list(WIDTHS),
        "length_slack": CAP_SLACK,
        "qtm_distances": list(DISTS),
        "axis_names": AXES,
        "actions": labels,
        "checkpoint_sha256": hashlib.sha256(blob).hexdigest(),
        "archive_sha256": ARCHIVE_SHA,
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "python": sys.version,
        "goal_ball_layer_sizes": cert.layer_sizes,
        "sampling": {},
        "seconds": {},
    }
    seen = set()
    out.mkdir(parents=True, exist_ok=True)
    with (out / "cases.jsonl").open("w") as f:
        for depth in DISTS:
            for kind in ("embedded", "coupled"):
                cases, audit = sample(cube, cert, depth, kind, total, embeds, seen)
                info["sampling"][f"{depth}/{kind}"] = audit
                rows = []
                starts = np.stack([s for s, path, w in cases])
                for s, path, witness in cases:
                    assert np.array_equal(replay(cube, cube.solved, path), s)
                    rows.append(
                        {
                            "stratum": kind,
                            "exact_qtm": depth,
                            "endpoint_sha256": digest(s),
                            "scramble_ids": path,
                            "scramble": [labels[i] for i in path],
                            "misplaced_stickers": int((s != cube.solved).sum()),
                            "axis_witnesses": [
                                None
                                if w is None
                                else {
                                    "slot": w,
                                    "coordinate": cube.pos[w].tolist(),
                                    "home_facet": int(s[w]),
                                    "current_facet": int(cube.solved[w]),
                                }
                                for w in witness
                            ],
                            "solutions": {},
                            "initial_embedded_action_mass": {},
                        }
                    )
                for model_name, model in models.items():
                    with torch.inference_mode():
                        for i in range(0, total, 4):
                            logits = model(graph, torch.from_numpy(starts[i : i + 4]))[1]
                            mass = logits.softmax(-1)[:, embeds].sum(-1)
                            for idx, value in enumerate(mass.tolist(), i):
                                rows[idx]["initial_embedded_action_mass"][model_name] = value
                    for width in WIDTHS:
                        key = f"{model_name}/{width}"
                        begin = time.perf_counter()
                        for i in range(0, total, 3):
                            block = starts[i : i + 3]
                            paths = beam_search(model, graph, block, width, depth + CAP_SLACK)
                            for j, p in enumerate(paths, i):
                                if p is None:
                                    rows[j]["solutions"][key] = None
                                    continue
                                if (
                                    not depth <= len(p) <= depth + CAP_SLACK
                                    or (len(p) - depth) % 2
                                    or not cube.is_solved(replay(cube, starts[j], p))
                                ):
                                    raise AssertionError(
                                        "Failed solution replay or distance certificate"
                                    )
                                rows[j]["solutions"][key] = {"ids": p, "moves": [labels[a] for a in p]}
                        info["seconds"][f"{depth}/{kind}/{key}"] = round(time.perf_counter() - begin, 3)
                for row in rows:
                    f.write(json.dumps(row) + "\n")
                f.flush()
                print(
                    depth,
                    kind,
                    {k: sum(r["solutions"][k] is not None for r in rows) for k in rows[0]["solutions"]},
                    flush=True,
                )
    (out / "metadata.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive", type=Path, required=True)
    p.add_argument("--out", type=Path, default=HERE / "results")
    p.add_argument("--per-cell", type=int, default=48)
    args = p.parse_args()
    experiment(args.archive, args.out, args.per_cell)
