"""Time the user-facing CLI from fresh process launch through verified plan JSON."""
import argparse,json,subprocess,sys,time
from pathlib import Path
import numpy as np
from trajectory import evaluate
from analyze import display_moves
from human_judge import canonical


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path);p.add_argument('--n',type=int,default=12)
    p.add_argument('--name',default='cold_cli');p.add_argument('--model',type=Path);p.add_argument('--beta',type=float)
    a=p.parse_args();source=list(map(json.loads,(a.root/'data'/'wca_benchmark.jsonl').read_text().splitlines()))
    ix=np.linspace(0,len(source)-1,a.n,dtype=int);times=[]
    for i in ix:
        row=source[i]
        cmd=[sys.executable,str(a.root/'solver'/'solve.py'),row['scramble'],'--json']
        if a.model:cmd+=['--model',str(a.model)]
        if a.beta is not None:cmd+=['--beta',str(a.beta)]
        begin=time.perf_counter(); completed=subprocess.run(cmd,text=True,capture_output=True,check=True);elapsed=time.perf_counter()-begin
        plan=json.loads(completed.stdout); assert evaluate(row['scramble_moves'],plan['moves'])['solved']
        assert canonical(display_moves(plan['instructions']))==canonical(plan['moves'])
        times.append(dict(id=row['id'],wall_seconds=elapsed,internal=plan['timing_s'],turns=len(plan['moves']),instructions=len(plan['instructions'])))
    values=[r['wall_seconds'] for r in times]
    result=dict(n=len(times),median=float(np.median(values)),p95=float(np.quantile(values,.95)),maximum=max(values),
                under2=sum(v<2 for v in values),under15=sum(v<15 for v in values),runs=times,
                model=str(a.model.name) if a.model else 'CLI default')
    (a.root/'assessment'/'results'/(a.name+'.json')).write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='runs'},flush=True)
if __name__=='__main__':main()
