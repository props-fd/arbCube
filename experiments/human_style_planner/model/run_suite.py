"""Run the five main policy architectures and three predeclared R-GCN ablations."""
import argparse
import subprocess
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
GROUPS={
 'primary':[('rgcn','rgcn',['--ensemble']),('rgcn_no_cubie','rgcn',['--drop-cubie']),('rgcn_no_aug','rgcn',['--no-augment']),('rgcn_no_pre','rgcn',['--no-pretrain'])],
 'others':[('gine','gine',[]),('mlp','mlp',[]),('gatv2','gatv2',[]),('transformer','transformer',[])]
}
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('group',choices=['primary','others','all']);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--refit',action='store_true',help='Retrain selected models and replace their existing checkpoints and result files.')
    a=p.parse_args()
    jobs=[j for g in (GROUPS if a.group=='all' else [a.group]) for j in GROUPS[g]]
    for name,model,extra in jobs:
        if not a.refit and (HERE/(name+'.json')).is_file():continue
        subprocess.run([sys.executable,str(HERE/'train.py'),'--name',name,'--kind',model,'--threads',str(a.threads)]+extra,check=True)
