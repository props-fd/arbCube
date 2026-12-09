"""Measure cold wall time from process start to verified complete output on 12 benchmark starts."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

from full_plans import ROOT, HERE, jsonlines, np, verify
from cube import display


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=HERE/"cold.json")
    args = p.parse_args()
    cases = jsonlines(ROOT/"data/wca_benchmark.jsonl")[::20]
    output = {}
    for script in ("beam", "solve"):
        times = []
        results = []
        for row in cases:
            moves = display(row["scramble_moves"])
            cmd = [sys.executable,"-B",str(HERE/(script+".py"))]
            if script=="beam":
                cmd += ["--scramble"]
            cmd += [moves,"--json"]
            t = time.perf_counter()
            raw = subprocess.check_output(cmd)
            duration = time.perf_counter()-t
            plan = json.loads(raw)
            verify(row["scramble_moves"],plan)
            times.append(duration)
            results.append({"id":row["id"],"s":duration,"turns":len(plan["moves"])})
        output[script] = {"starts":len(times),"median":float(np.median(times)),"max":max(times),
                          "under2":sum(t<2 for t in times),"under15":sum(t<15 for t in times),"cases":results}
        print(script, output[script]["median"],output[script]["max"],flush=True)
    args.out.write_text(json.dumps(output,indent=2)+"\n")


if __name__=="__main__":
    main()

