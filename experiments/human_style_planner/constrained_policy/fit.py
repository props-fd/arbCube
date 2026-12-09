"""Sweep the ranking supervision and number of channels on the development split."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F
from network import Ranker
from leaf import Backup

HERE=Path(__file__).resolve().parent


def data(cache, name, device, leaf):
    arr = np.load(cache / f"{name}.npz")
    return tuple(torch.as_tensor(t,device=device) for t in
                 [np.load(cache / (f"{name}-leaf.npy" if leaf else f"{name}-x.npy")), arr["y"], arr["q"]])


@torch.inference_mode()
def evaluate(model,data):
    x,y,q=data
    model.eval()
    pred=torch.cat([model(v) for v in x.split(96)])
    weight=y/y.sum(1,keepdim=True)
    nll=-(weight*(-3*pred).log_softmax(1)).sum(1).mean().item()
    hit=y[torch.arange(len(y),device=y.device),pred.argmin(1)].float().mean().item()
    return dict(nll=nll,hit=hit,q_mae=(pred-q).abs().mean().item())


def fit(args):
    torch.set_num_threads(2)
    device=args.device
    leaf=all(c.startswith('leaf_') for c in args.configs)
    assert leaf or not any(c.startswith('leaf_') for c in args.configs)
    training=data(args.cache,'train',device,leaf)
    valid=data(args.cache,'validation',device,leaf)
    args.out.mkdir(exist_ok=True,parents=True)
    for config in args.configs:
        kind,width,aux,seed=config.split(':')
        width,aux,seed=int(width),float(aux),int(seed)
        name=config.replace(':','_')
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        model=(Backup(kind,width) if leaf else Ranker(kind,width)).to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.003)
        best=float('inf'); curve=[]
        tic=time.monotonic()
        for epoch in range(args.epochs):
            model.train()
            for i in np.array_split(rng.permutation(len(training[0]))[:args.rows], (args.rows+args.batch-1)//args.batch):
                x,y,q=(v[i] for v in training)
                pred=model(x)
                tar=y/y.sum(1,keepdim=True)
                ce=-(tar*(-3*pred).log_softmax(1)).sum(1).mean()
                loss=ce+aux*F.smooth_l1_loss(pred,q.float(),beta=.35)
                opt.zero_grad(set_to_none=True); loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),3);opt.step()
            if (epoch+1) in (int(.6*args.epochs),int(.85*args.epochs)):
                for g in opt.param_groups:g["lr"]*=.5
            stat=evaluate(model,valid)
            curve.append(stat)
            if stat["nll"]<best:
                best=stat["nll"]
                torch.save(dict(kind=kind,width=width,state={k:v.cpu() for k,v in model.state_dict().items()}),args.out/f"{name}.pt")
            print(name,epoch+1,round(stat["hit"],4),round(stat["nll"],4),flush=True)
        record=dict(kind=kind,width=width,aux=aux,seed=seed,examples=len(training[0]),
                    rows_per_epoch=args.rows,batch=args.batch,epochs=args.epochs,validation=curve,
                    device=str(next(model.parameters()).grad.device),
                    optimizer_device=str(next(iter(opt.state.values()))["exp_avg"].device),
                    parameters=sum(p.numel() for p in model.parameters()),seconds=time.monotonic()-tic)
        (args.out/f"{name}.json").write_text(json.dumps(record,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache",required=True,type=Path)
    p.add_argument("--out",type=Path,default=HERE/"results")
    p.add_argument("--device",default="cpu")
    p.add_argument("--configs",nargs="+",required=True)
    p.add_argument("--rows",type=int,default=16000)
    p.add_argument("--batch",type=int,default=256)
    p.add_argument("--epochs",type=int,default=10)
    fit(p.parse_args())
