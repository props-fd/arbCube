"""Evaluate frozen enlarged CUDA models on every independent confirmation board."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
from compare import interval

HERE=Path(__file__).resolve().parent
def compare_confirmations(folder):
    rows={}
    for name in ['wide_graph','wide_shared','wide_rewired','wide_boost','big_graph','big_shared','big_rewired','big_boost_reg','big_boost','ceil_six']:
        p=folder/(name+'.npz')
        if p.exists():
            with np.load(p) as f:rows[name]=dict(f)
    if 'wide_graph' not in rows:return
    graph=rows['wide_graph']
    out={}
    for name,r in rows.items():
        assert all(np.array_equal(graph[k],r[k]) for k in ['board','grammar','depth'])
        best=(r['length']==r['depth']).astype(int); solved=(r['length']>=0).astype(int)
        out[name]={'cases':len(best),'shortest':int(best.sum()),'solved':int(solved.sum()),
            'graph_minus_shortest_pp':interval((graph['length']==graph['depth']).astype(int)-best),
            'graph_minus_solved_pp':interval((graph['length']>=0).astype(int)-solved)}
    (folder/'wide_comparison.json').write_text(json.dumps(out,indent=2)+'\n')
def run(a):
    deadline=time.monotonic()+a.wait_minutes*60
    for kind in a.methods:
        ck=a.controls/'selection.json' if kind=='boost' else a.weights/(kind+'.pt')
        while not ck.exists():
            if time.monotonic()>=deadline:raise FileNotFoundError(ck)
            time.sleep(5)
        cp='wide_'+kind
        for folder,script in [('confirmation','rollout.py'),('two_end_confirmation','two_ended.py')]:
            output=a.out/folder;output.mkdir(exist_ok=True,parents=True)
            if (output/(cp+'.npz')).exists() and (output/(cp+'.jsonl.gz')).exists():continue
            command=[sys.executable,'-B',str(HERE/script),'--drill',str(a.drill),'--out',str(output),
                '--methods',cp,'--pattern',str(a.mixed),'--depth-weights',str(a.weights),'--depth-controls',str(a.controls),'--panel',str(a.panel)]
            if folder.startswith('two'):command+=['--forward',str(a.out/'confirmation')]
            subprocess.run(command,check=True)
            print('Saved',output/(cp+'.jsonl.gz'),flush=True)
    for folder in ['confirmation','two_end_confirmation']:
        compare_confirmations(a.out/folder)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--drill',type=Path,default=HERE.parent.parent)
    p.add_argument('--mixed',type=Path,default=HERE.parent/'mixed')
    p.add_argument('--panel',type=Path,default=HERE.parent/'data'/'confirmation.npz')
    p.add_argument('--weights',type=Path,default=HERE.parent/'cloud'/'vertex_wide'/'result'/'wide_large')
    p.add_argument('--controls',type=Path,default=HERE.parent/'evaluation'/'scaled_controls')
    p.add_argument('--out',type=Path,default=HERE)
    p.add_argument('--wait-minutes',type=float,default=0)
    p.add_argument('--methods',nargs='+',choices=['graph','shared','rewired','boost'],default=['graph','shared','rewired','boost'])
    run(p.parse_args())
