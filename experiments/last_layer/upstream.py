"""Locate the shared NxN simulator and the matching frozen imitation policy."""
import os
from pathlib import Path

PIN = "4b871796cbbf1f84b22fb4e492448ca2faf9e4b6"
HERE = Path(__file__).resolve().parent
cached = HERE / "cache" / "reproduction" / PIN / "nxn_reduction"
checkout = HERE.parents[1] / "nxn_reduction"
UPSTREAM = Path(os.environ.get("ARBCUBE_UPSTREAM", cached if cached.is_dir() else checkout))
if not (UPSTREAM / "cube/sim.py").is_file():
    raise ImportError("Missing NxN simulator. Run experiments/reproduce.sh prepare from the repository.")
