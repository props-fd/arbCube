"""Measure steady-state first-move and complete-rollout CPU time at fixed batch sizes."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from rollout import make_scorer,rollout
from runtime import inference_bank as bank_for
from planner import get_obs

def bench(thunk,divisor):
    t=time.perf_counter();v=thunk()
    return 1000*(time.perf_counter()-t)/divisor,v
def main(a):
    sys.path.insert(0,str(a.drill));from hybrid_plan import bridge
    bank,goal=bank_for(a.drill);end=bridge(bank,goal,4)
    torch.set_num_threads(2)
    f=np.load(a.panel); b=np.repeat(f['board'][:64],4);g=np.tile(np.arange(4,dtype=np.uint8),64)
    a.out.mkdir(exist_ok=True,parents=True)
    for method in a.methods:
        scorer=make_scorer(method,a)
        def one(bb,gg):
            x,nx=get_obs(bank,bb,gg);return scorer(bb,gg,x)
        one(b[:1],g[:1]);rollout(bank,end,scorer,b[:1],g[:1],24)
        rec={}
        for n in (1,128):
            moves=[]; attempts=[];number_solved=0
            if n==1:
                for i in range(32):
                    moves.append(bench(lambda:one(b[i:i+1],g[i:i+1]),1)[0])
                    dt,(paths,q)=bench(lambda:rollout(bank,end,scorer,b[i:i+1],g[i:i+1],24),1)
                    attempts.append(dt);number_solved+=int(paths[0] is not None)
            else:
                for _ in range(3):
                    for off in (0,128):
                        bb,gg=b[off:off+n],g[off:off+n]
                        moves.append(bench(lambda:one(bb,gg),n)[0])
                        dt,(paths,q)=bench(lambda:rollout(bank,end,scorer,bb,gg,24),n)
                        attempts.append(dt);number_solved+=sum(p is not None for p in paths)
            rec[str(n)]=dict(decision_median_ms=float(np.median(moves)),solve_attempt_mean_ms=float(np.mean(attempts)),
                throughput_ms_per_returned_full_solution=(n*sum(attempts)/number_solved if number_solved else None),
                attempted=n*len(attempts),returned=number_solved)
        (a.out/(method+'.json')).write_text(json.dumps(rec,indent=2)+'\n')
        print(method,rec,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--drill',type=Path,required=True);p.add_argument('--panel',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--methods',nargs='+',required=True)
    for k in ['pattern','pattern-weights','sym-weights','depth-controls','depth-weights','residual-weights','macro','macro-weights','dual-plugin','dual','dual-weights']:p.add_argument('--'+k,type=Path)
    with threadpool_limits(2):main(p.parse_args())
