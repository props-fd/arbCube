"""Count complete 3D solves and move labels, and check whether the two views match."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def rows(path):
    with path.open("rb") as file:
        records = (line.strip() for line in file if line.strip())
        for state in records:
            try:
                value = next(records)
            except StopIteration as exc:
                raise ValueError(f"Missing move record in {path}") from exc
            yield state, value


def inventory(data):
    total = Counter()
    counted = {}
    seen = set()
    labels = {a.encode() + suffix for a in "URFDLB" for suffix in (b"", b"'", b"2")}
    for shard in [*range(10), 99]:
        n = Counter()
        digest = hashlib.sha256()
        for state, word in rows(data / f"training.{shard}"):
            moves = word.split()
            assert set(moves) <= labels and len(state.split()) == 54
            seen.add(b"".join(state.split()))
            digest.update(b" ".join(moves) + b"\n")
            n["complete_solves"] += 1
            n["face_turns"] += len(moves)
            n["quarter_turns"] += len(moves) + sum(m.endswith(b"2") for m in moves)
        seq_digest = hashlib.sha256()
        moves = []
        for _, label in rows(data / f"training.seq.{shard}"):
            if label == b"#":
                seq_digest.update(b" ".join(moves) + b"\n")
                moves.clear()
                n["terminal_records"] += 1
            else:
                assert label in labels
                moves.append(label)
                n["action_records"] += 1
        assert not moves
        word_hash_match = digest.digest() == seq_digest.digest()
        counted[str(shard)] = dict(n, identical_move_sequences=word_hash_match)
        total.update(n)
    return dict(per_shard=counted, total=dict(total), unique_native_starts=len(seen))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    s = inventory(args.data)
    if args.output:
        args.output.write_text(json.dumps(s, indent=2) + "\n")
    print(json.dumps(s["total"]), "unique start states", s["unique_native_starts"])
    print("Shards with identical word-by-word action records:",
          sum(r["identical_move_sequences"] for r in s["per_shard"].values()))
