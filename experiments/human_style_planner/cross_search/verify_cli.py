"""Measure fresh-process time and check the combined planner against archived outputs."""
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/"solver"))
from cube import display

def main():
    records=list(map(json.loads,(HERE/'results/combined_piece.jsonl').read_text().splitlines()))
    report=[]
    for i in np.linspace(0,len(records)-1,12,dtype=int):
        row=records[i]; start=time.perf_counter()
        raw=subprocess.check_output([sys.executable,str(ROOT/"search_extension/solve.py"),display(row["scramble_moves"]),"--short-cross","--json"])
        elapsed=time.perf_counter()-start
        plan=json.loads(raw)
        assert plan["verified"] and plan["moves"]==row["moves"] and plan["instructions"]==row["instructions"]
        report.append(dict(id=row["id"],wall_seconds=elapsed,turns=plan["htm"],instructions=len(plan["instructions"])))
        if i==0:(HERE/"example_plan.json").write_text(json.dumps(plan,indent=2))
    seconds=[r["wall_seconds"] for r in report]
    result=dict(n=len(seconds),median=float(np.median(seconds)),maximum=max(seconds),
                under2=sum(v<2 for v in seconds),under15=sum(v<15 for v in seconds),runs=report)
    (HERE/"cold.json").write_text(json.dumps(result,indent=2))
    print({k:v for k,v in result.items() if k!="runs"})

if __name__=="__main__":main()
