"""Print a held-out scramble and both a known and a learned return path."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def format_move(move):
    axes = "XYZW"
    face = axes[move["layer_axis"]] + ("+" if move["layer"] > 0 else "-")
    plane = axes[move["from_axis"]] + axes[move["toward_axis"]]
    return f"{face}[{plane}{'+' if move['sign'] > 0 else '-'}]"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", type=int, help="test.jsonl case ID; default is first solved depth-six case")
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--regime", default="finetune")
    parser.add_argument("--training-states", type=int, default=2048)
    parser.add_argument("--results", type=Path, default=HERE / "results")
    args = parser.parse_args()
    spec = json.loads((args.results / "metadata.json").read_text())["moves"]
    with (args.results / "paths_ranks.jsonl").open() as f:
        run = next((r for r in map(json.loads, f) if (r["seed"], r["regime"], r["training_states"])
                    == (args.seed, args.regime, args.training_states)), None)
    if run is None:
        parser.error("That model, seed, and training budget were not evaluated.")
    row = next((p for p in run["paths"] if
                (p["solution"] is not None if args.case is None else p["case"] == args.case)), None)
    if row is None:
        parser.error("No matching evaluated start. Search cases have depth six.")
    def display(path):
        return " ".join(format_move(spec[m]) for m in path)
    inverse = [spec[m]["inverse_id"] for m in reversed(row["scramble"])]
    print("Case", row["case"], "seed", args.seed, args.regime, "after", args.training_states, "states")
    print("Scramble           ", display(row["scramble"]))
    print("Generating inverse ", display(inverse))
    print("Beam solution      ", display(row["solution"]) if row["solution"] is not None else "budget exhausted")


if __name__ == "__main__":
    main()
