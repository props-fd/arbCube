"""Training-frequency and interpolated Markov baselines for next human move."""
import argparse,json
from pathlib import Path
import numpy as np
import torch
from train import read,summarize
def main():
    root=Path(__file__).resolve().parent
    ds=read(root.parent/'data'/'human_states.npz');s=ds['split'].numpy();a=ds['move'].numpy()
    sid=ds['solve_id'].numpy()
    prev=np.full(len(a),27,dtype=np.int16);prev2=prev.copy()
    e=np.flatnonzero(sid[1:]==sid[:-1])+1;prev[e]=a[e-1];prev2[e]=prev[e-1]
    tr=np.flatnonzero(s==0);te=np.flatnonzero(s==2)
    C=np.bincount(a[tr],minlength=27)+1;u=C/C.sum()
    B=np.zeros((28,27));np.add.at(B,(prev[tr],a[tr]),1);B=(B+12*u)/(B.sum(1,keepdims=True)+12)
    T=np.zeros((28,28,27));np.add.at(T,(prev2[tr],prev[tr],a[tr]),1);T=(T+30*B[None,:,:])/(T.sum(2,keepdims=True)+30)
    prior=np.bincount(ds['stage'][tr].numpy(),minlength=7)+1
    st=torch.log(torch.tensor(prior/prior.sum(),dtype=torch.float32)).expand(len(te),-1)
    d=torch.full((len(te),),float(ds['remaining'][tr].float().mean()))
    report={}
    for k,p in {'global_move_frequency':np.broadcast_to(u,(len(te),27)),'previous_two_moves':T[prev2[te],prev[te]]}.items():
        report[k]=summarize((torch.tensor(np.log(p),dtype=torch.float32),st,d),ds,te)
    (root/'baselines.json').write_text(json.dumps(report,indent=2))
    print({k:(r['top1'],r['top3']) for k,r in report.items()})
if __name__=='__main__':main()
