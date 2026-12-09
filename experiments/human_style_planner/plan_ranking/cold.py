"""Time full graph-memory solves from process startup and independently replay every result."""
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"temporal_planner"))
from full_plans import jsonlines,verify
from cube import display


def main():
    cases=jsonlines(ROOT/"data/wca_benchmark.jsonl")[::20]
    measurements=[]
    for c in cases:
        cmd=[sys.executable,"-B",str(HERE/"guided.py"),"memory","--scramble",display(c["scramble_moves"])]
        begin=time.perf_counter()
        rec=json.loads(subprocess.check_output(cmd))
        duration=time.perf_counter()-begin
        verify(c["scramble_moves"],rec)
        measurements.append({"id":c["id"],"seconds":duration,"turns":len(rec["moves"]),"steps":len(rec["instructions"])})
    times=np.array([r["seconds"] for r in measurements])
    result={"runs":measurements,"median":float(np.median(times)),"max":float(times.max()),
            "under2":int((times<2).sum()),"under15":int((times<15).sum()),
            "description":"Wall time includes a fresh interpreter, model and in-memory index, search, internal verification, and JSON output."}
    (HERE/"results/memory_cold.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()

