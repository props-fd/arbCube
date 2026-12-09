#!/usr/bin/env bash
# Rebuild the cube experiments in an isolated output tree.
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$here/.." && pwd -P)
source_repo=${SOURCE_REPO:-$repo}
run=${RUN_DIR:-$here/last_layer/cache/reproduction}
raw=${RAW_DIR:-$source_repo/data/raw/cfop-v1}
python=${PYTHON:-python}
data_python=${DATA_PYTHON:-$python}
train_python=${TRAIN_PYTHON:-$python}
pyg_python=${PYG_PYTHON:-$python}
pin=4b871796cbbf1f84b22fb4e492448ca2faf9e4b6
stage=${1:-all}
if [[ $# -gt 0 ]]; then shift; fi

usage() {
    cat <<'HELP'
Usage: experiments/reproduce.sh STAGE
Stages: prepare, raw, graph, timing, library, train, rank, pyg, evaluate, full, figures,
        transfer, prospective, solve [solver options], all.
The default destination is experiments/last_layer/cache/reproduction/.
Override SOURCE_REPO, RUN_DIR, RAW_DIR, PYTHON, DATA_PYTHON, TRAIN_PYTHON or PYG_PYTHON.
See experiments/REPRODUCE.md for dependencies and replay order.
HELP
}
case "$stage" in
    -h|--help|help) usage; exit 0 ;;
    prepare|raw|graph|timing|library|train|rank|pyg|evaluate|full|figures|transfer|prospective|solve|all) ;;
    *) usage >&2; exit 2 ;;
esac
if [[ "$stage" != solve && $# -gt 0 ]]; then usage >&2; exit 2; fi

mkdir -p "$run"
run=$(cd "$run" && pwd -P)
marker="$run/.arbcube-reproduction"
if [[ ! -f "$marker" ]]; then
    if [[ -n "$(ls -A "$run")" ]]; then
        echo "RUN_DIR must be empty or contain a prior arbCube reproduction: $run" >&2
        exit 1
    fi
    touch "$marker"
fi
if [[ ! -e "$run/$pin" ]]; then
    if ! git -C "$source_repo" cat-file -e "$pin^{commit}"; then
        echo "The source checkout needs commit $pin. Fetch arbCube's main history and retry." >&2
        exit 1
    fi
    temp=$(mktemp -d "$run/upstream.XXXXXX")
    git -C "$source_repo" archive "$pin" nxn_reduction cubetransfer.zip | tar -xf - -C "$temp"
    mv "$temp" "$run/$pin"
fi
export ARBCUBE_UPSTREAM="$run/$pin/nxn_reduction"
last="$run/experiments/last_layer"
transfer="$run/experiments/transfer_audit"
mkdir -p "$last/results" "$transfer/results"
cp "$here"/last_layer/*.py "$last/"
cp "$here"/transfer_audit/*.py "$transfer/"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$run/matplotlib}"
export PYTHONDONTWRITEBYTECODE=1

get_raw() {
    "$data_python" - "$raw" "$here/last_layer/results" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

raw, evidence = map(Path, sys.argv[1:])
sources = json.loads((evidence / "macro_library.json").read_text())["sources"]
heldout = json.loads((evidence / "library_ablation.json").read_text())["heldout"]
expected = {r["file"]:r["file_sha256"] for r in sources}
expected[heldout["shard"]] = heldout["source_sha256"]
if not any(raw.rglob("training.*")):
    import kagglehub
    raw.mkdir(parents=True, exist_ok=True)
    kagglehub.dataset_download("antbob/rubiks-cube-cfop-solutions/versions/1", output_dir=str(raw))
for name, digest in expected.items():
    candidates = list(raw.rglob(name))
    if len(candidates) != 1 or hashlib.sha256(candidates[0].read_bytes()).hexdigest() != digest:
        raise SystemExit(f"Missing, duplicated or unexpected dataset shard {name} under {raw}")
print(f"Verified {len(expected)} CFOP solution shards at {raw}")
PY
}

run_stage() {
    local job=$1
    echo "arbCube $job"
    case "$job" in
        prepare) echo "Pinned simulator and archive at $run/$pin" ;;
        raw) get_raw ;;
        graph) "$data_python" "$last/build_graph.py" --raw-dir "$raw" ;;
        timing) "$train_python" "$here/last_layer/runtime.py" --graph "$last/cache/graph.npz" --output "$last/results/runtime.json" ;;
        library) "$data_python" "$last/library_ablation.py" --raw-dir "$raw" ;;
        train) "$train_python" "$last/train.py" ;;
        rank) "$train_python" "$last/rank.py" ;;
        pyg) "$pyg_python" "$last/verify_pyg.py" ;;
        evaluate) "$train_python" "$last/evaluate.py" ;;
        full) "$pyg_python" "$last/full_scrambles.py" --raw-dir "$raw" ;;
        figures) "$train_python" "$last/figures.py" ;;
        transfer)
            "$train_python" "$transfer/audit.py" --archive "$run/$pin/cubetransfer.zip" --budget narrow
            "$train_python" "$transfer/audit.py" --archive "$run/$pin/cubetransfer.zip" --budget archive_width
            "$train_python" "$transfer/summarize.py" ;;
        prospective)
            "$train_python" "$transfer/audit.py" --archive "$run/$pin/cubetransfer.zip" --budget prospective
            "$train_python" "$transfer/prospective_summary.py" ;;
    esac
}

case "$stage" in
    all) for job in raw graph timing library train rank pyg evaluate full figures transfer prospective; do run_stage "$job"; done ;;
    solve) "$train_python" "$here/last_layer/solve.py" "$@" ;;
    *) run_stage "$stage" ;;
esac
echo "Run directory: $run"
