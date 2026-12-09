"""Fit the cubie graph or matched degree-preserving control, selecting by validation NLL."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from cubie_policy import CubiePolicy
from history_train import histories, prior, predict
from train import read, sample, batch_loss, summarize
from history_policy import open_history_policy

HERE = Path(__file__).resolve().parent


def train(args):
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    ds = read(HERE.parent/'data/human_states.npz')
    hist = histories(ds)
    splits = ds['split'].numpy()
    tr = np.flatnonzero(splits == 0)
    val = sample(np.flatnonzero(splits == 1),8192,np.random.default_rng(107))
    rng = np.random.default_rng(351 if not args.start_from else 8702)
    model = CubiePolicy(use_edges=not args.rewired)
    model.prior.copy_(prior(ds,hist,tr))
    if args.start_from:
        model = open_history_policy(args.start_from)
        if model.config["use_edges"] == args.rewired:
            raise ValueError("Checkpoint graph differs from requested control")
    param_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=.015)
    name = 'cubie_rewired' if args.rewired else 'cubie_graph'
    if args.seed != 737:
        name += '_seed' + str(args.seed)
    if args.name:
        name = args.name
    path = HERE/'checkpoints'/(name+'.pt')
    pending = np.empty(0,dtype=int)
    selected = 0
    if args.start_from:
        best = summarize(predict(model,ds,hist,val),ds,val,False)['move_nll']
        torch.save(dict(config=model.config,state_dict=model.state_dict()),path)
    else:
        best = float('inf')
    results = []
    start = time.monotonic()
    for epoch in range(args.epochs):
        while len(pending) < args.epoch_size:
            pending = np.concatenate([pending, rng.permutation(tr)])
        ix,pending = pending[:args.epoch_size],pending[args.epoch_size:]
        model.train()
        for group in torch.from_numpy(ix).split(args.batch):
            optimizer.zero_grad(set_to_none=True)
            pred = model(ds['state'][group],hist[group])
            loss = batch_loss(pred, ds['move'][group].long(),ds['stage'][group].long(),ds['remaining'][group].float())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),3)
            optimizer.step()
        metrics = summarize(predict(model,ds,hist,val),ds,val,False)
        results.append(metrics)
        if metrics['move_nll'] < best:
            best = metrics['move_nll']
            selected = epoch+1
            tmp = path.with_suffix('.tmp')
            torch.save(dict(config=model.config,state_dict=model.state_dict()),tmp)
            tmp.replace(path)
        # Decrease the learning rate in the final third, with schedule identical across controls.
        if epoch+1 in (round(args.epochs*.65), round(args.epochs*.85)):
            for group in optimizer.param_groups:
                group['lr'] *= .45
        print(name, epoch+1, 'validation top1 / NLL', round(metrics['top1'],4),round(metrics['move_nll'],4),
              'seconds', round(time.monotonic()-start,1),flush=True)
    model.load_state_dict(torch.load(path,weights_only=True)['state_dict'])
    te = np.flatnonzero(splits == 2)
    tst = summarize(predict(model,ds,hist,te),ds,te)
    summary = dict(model=name,config=model.config,n_parameters=param_count,training_rows=len(tr),
                   validation_rows=len(val),test_rows=len(te),presentations=args.epochs*args.epoch_size,
                   seed=args.seed,batch=args.batch,selected_by='minimum validation next-move negative log likelihood',
                   selected_epoch=selected,validation_by_epoch=results,test=tst,runtime_seconds=time.monotonic()-start)
    if args.start_from:
        summary.update(parent_checkpoint=args.start_from.name,initial_learning_rate=args.lr,
                       previous_presentations=args.previous_presentations,
                       cumulative_presentations=args.previous_presentations+summary['presentations'])
    (HERE/(name+'.json')).write_text(json.dumps(summary,indent=2))
    print(name,'test',{k:v for k,v in tst.items() if k!='subgroups'},flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rewired',action='store_true')
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--epochs',type=int,default=15)
    parser.add_argument('--epoch-size',type=int,default=110592)
    parser.add_argument('--batch',type=int,default=384)
    parser.add_argument('--seed',type=int,default=737)
    parser.add_argument('--start-from',type=Path)
    parser.add_argument('--lr',type=float,default=.0016)
    parser.add_argument('--name')
    parser.add_argument('--previous-presentations',type=int,default=0)
    train(parser.parse_args())
