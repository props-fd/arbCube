"""Fit same-size 3D models with every training demonstration and all-layer practice."""
import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "models")]
from geometry.cfop_layout import COLORS, RAW_INDEX
from geometry.puzzle import Cube
from models.scorer import ActionScorer, SEEDS, save
from train import fit, independent_walks

OUT = HERE / "source"
FACE_TURNS = tuple(face + prime for face in "RLUDFB" for prime in ("", "'"))
N_SOLVES = 100000
N_PRACTICE = 16384
N_REHEARSAL = 4096


def read_corpus(directory):
    """Read all 10 training shards and pack the original complete action words."""
    turn_codes = {t.encode(): bytes((i,)) for i, t in enumerate(FACE_TURNS)}
    for i, face in enumerate("RLUDFB"):
        turn_codes[(face + "2").encode()] = bytes((2*i, 2*i))
    packed = bytearray()
    offsets = [0]
    manifest = []
    raw_rows = []
    n_face_turns = 0
    for shard in range(10):
        path = directory / f"training.{shard}"
        raw = path.read_bytes()
        lines = [l for l in raw.splitlines() if l.strip()]
        assert len(lines) == 20000
        for i in range(0, len(lines), 2):
            native = lines[i].split()
            if len(native) != 54:
                raise ValueError(f"Expected 54 raw stickers in shard {shard}, row {i//2}")
            raw_rows.append(b"".join(native))
            tokens = lines[i+1].split()
            n_face_turns += len(tokens)
            packed.extend(b"".join(turn_codes[t] for t in tokens))
            offsets.append(len(packed))
        manifest.append(dict(shard=path.name, records=len(lines)//2,
                             sha256=hashlib.sha256(raw).hexdigest()))
    offsets = np.array(offsets, dtype=np.int32)
    lengths = np.diff(offsets)
    positions = np.random.default_rng(386241).integers(lengths, dtype=np.int32)
    # Native facelet strings are translated with the original validated mapping.
    letters = np.frombuffer(b"".join(raw_rows), dtype=np.uint8).reshape(-1, 54)
    palette = np.full(256, 255, dtype=np.uint8)
    for letter, value in COLORS.items():
        palette[ord(letter)] = value
    native = np.ascontiguousarray(palette[letters[:, RAW_INDEX]])
    assert native.max() == 5 and len(positions) == N_SOLVES
    words = np.frombuffer(packed, dtype=np.uint8)
    meta = dict(shards=manifest, demonstration_records=len(positions),
                native_start_colors_unique=len({a.tobytes() for a in native}),
                stored_face_turns=n_face_turns, expanded_quarter_turns=len(words),
                decision_seed=386241, selected_quarter_turns=len(positions),
                decision_sha256=hashlib.sha256(positions.astype("<i4").tobytes()).hexdigest(),
                source_practice=N_PRACTICE, rehearsed_decisions=N_REHEARSAL,
                reserved_shard="training.99")
    return offsets, words, positions, native, meta


def load_replayer(build):
    src = HERE / "source_replay.cpp"
    flag, extension = ("-dynamiclib", ".dylib") if sys.platform == "darwin" else ("-shared", ".so")
    compiled = build / ("replay" + extension)
    subprocess.run([os.environ.get("CXX", "c++"), "-O3", "-std=c++17", "-fPIC",
                    flag, str(src), "-o", str(compiled)], check=True)
    replay = ctypes.CDLL(str(compiled)).replay_decisions
    replay.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 7
    replay.restype = ctypes.c_int
    return replay


def source_decisions(cube, corpus, replay):
    offsets, words, positions, native, _ = corpus
    moves = np.array([cube.cfop(t)[0] for t in FACE_TURNS])
    gathers = np.ascontiguousarray(cube.gather[cube.inv[moves]])
    selected = np.empty((len(positions), len(cube.solved)), np.uint8)
    raw = native if cube.n == 3 else None
    args = (cube.solved, gathers, offsets, words, positions, raw, selected)
    bad = replay(len(selected), selected.shape[1],
                 *(None if x is None else x.ctypes.data for x in args))
    if bad != -1:
        raise ValueError(f"Native archived sticker state does not match row {bad}")
    # Verify sampled decisions with the independent forward-scatter simulator.
    for r in np.random.default_rng(34839).choice(len(selected), 128, replace=False):
        suffix = moves[words[offsets[r]+positions[r]:offsets[r+1]]]
        assert np.array_equal(cube.replay(selected[r], suffix), cube.solved)
    labels = torch.nn.functional.one_hot(
        torch.from_numpy(moves[words[offsets[:-1] + positions]]), num_classes=cube.M).bool()
    return selected, labels


def features(cube, states):
    """Build the reusable float features once without duplicating a full-size tensor."""
    x = torch.empty((len(states), cube.M, 59), dtype=torch.float32)
    for i in range(0, len(states), 128):
        x[i:i+128] = torch.from_numpy(cube.features(states[i:i+128]))
    return x


def train_side(side, corpus, replay):
    cube = Cube(side, 3)
    states, labels = source_decisions(cube, corpus, replay)
    hashes = {hashlib.sha256(s.tobytes()).hexdigest() for s in states}
    sim_states, sim_labels, sim_ids = independent_walks(cube, N_PRACTICE, 398214+side, hashes)
    if len(set(sim_ids)) != N_PRACTICE or set(sim_ids) & hashes:
        raise ValueError("Simulated source states overlap")
    rehearsal = np.random.default_rng(195231).choice(len(states), N_REHEARSAL, replace=False)
    demo = features(cube, states)
    mixed_states = np.concatenate((sim_states, states[rehearsal]))
    mixed = features(cube, mixed_states)
    mixed_labels = torch.cat([torch.from_numpy(sim_labels), labels[rehearsal]])
    for seed in SEEDS:
        torch.manual_seed(seed)
        model = ActionScorer(59)
        fit(model, (demo, labels), 4, 256, 0.005, seed+101)
        fit(model, (mixed, mixed_labels), 6, 256, 0.004, seed+207)
        path = OUT / f"side{side}_seed{seed}.npz"
        temporary = path.with_suffix(".part.npz")
        save(model, temporary)
        temporary.replace(path)
        print(f"Ready {path.name}", flush=True)
    info = dict(side=side, demonstration_examples=len(states),
                unique_demonstration_positions=len(hashes), practice_examples=len(sim_ids),
                native_archived_starts_verified=len(states) if side == 3 else 0,
                independent_sampled_suffix_replays=128,
                practice_hash=hashlib.sha256("\n".join(sim_ids).encode()).hexdigest())
    (OUT / f"side{side}_provenance.json").write_text(json.dumps(info, indent=2)+"\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="directory with training.0 through training.9")
    p.add_argument("--sizes", type=int, nargs="+", default=[2,3,4,5])
    args = p.parse_args()
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    corpus = read_corpus(args.data)
    (OUT / "corpus.json").write_text(json.dumps(corpus[-1], indent=2)+"\n")
    with tempfile.TemporaryDirectory() as build:
        replay = load_replayer(Path(build))
        for n in args.sizes:
            print(f"Preparing side {n}", flush=True)
            train_side(n, corpus, replay)

if __name__ == "__main__":
    main()
