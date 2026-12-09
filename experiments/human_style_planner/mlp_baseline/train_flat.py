"""Match the data order, targets, optimization budget and validation rule in model/train_cubie.py."""
import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from flat_policy import FlatPieceMLP, encode

HERE = Path(__file__).resolve().parent


@torch.inference_mode()
def predict(net, x, ids):
    net.eval()
    parts = [[],[],[]]
    for block in ids.split(512):
        a,b,c = net(*(v[block] for v in x))
        for rows,v in zip(parts,(a.log_softmax(1),b.log_softmax(1),c)):
            rows.append(v.cpu())
    return tuple(torch.cat(rows) for rows in parts)


def train(args):
    sys.path.insert(0,str(args.root.resolve()/'model'))
    from cubie_policy import geometry
    from train import read,sample,batch_loss,summarize
    from history_train import histories,prior
    ds = read(args.root/'data/human_states.npz')
    h = histories(ds)
    split = ds['split'].numpy()
    train_rows = np.flatnonzero(split==0)
    val = sample(np.flatnonzero(split==1),8192,np.random.default_rng(107))
    test = np.flatnonzero(split==2)
    device = args.device
    if device=='mps':
        if not torch.backends.mps.is_available():
            raise RuntimeError('Local Metal GPU unavailable')
    torch.set_num_threads(2)
    xs = (*encode(ds['state'].numpy(),geometry), h.numpy().astype(np.uint8))
    x = tuple(torch.from_numpy(v).to(device) for v in xs)
    y,stage,rem = (ds[k].to(device) for k in ('move','stage','remaining'))
    dval = torch.tensor(val,device=device)
    args.output.mkdir(parents=True,exist_ok=True)
    for seed in args.seeds:
        t=time.monotonic()
        torch.manual_seed(seed)
        rn = np.random.default_rng(351)
        net = FlatPieceMLP().to(device)
        net.prior.copy_(prior(ds,h,train_rows).to(device))
        opt = torch.optim.AdamW(net.parameters(),lr=.0016,weight_decay=.015)
        pending = np.empty(0,dtype=int)
        best = np.inf
        records=[]
        steps=0
        path = args.output/f'seed{seed}.pt'
        for ep in range(1,16):
            while len(pending)<110592:
                pending=np.concatenate((pending,rn.permutation(train_rows)))
            ids,pending=pending[:110592],pending[110592:]
            net.train()
            for ids_block in torch.tensor(ids,device=device).split(384):
                dl = batch_loss(net(*(v[ids_block] for v in x)),y[ids_block].long(),stage[ids_block].long(),
                                rem[ids_block].float())
                opt.zero_grad(set_to_none=True)
                dl.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),3)
                opt.step()
                steps+=1
                if steps==1:
                    proof = {'loss':str(dl.device),'gradient':str(net.move.weight.grad.device),
                             'optimizer_first_moment':str(opt.state[net.move.weight]['exp_avg'].device)}
            stats = summarize(predict(net,x,dval),ds,val,False)
            records.append(stats)
            if stats['move_nll']<best:
                best=stats['move_nll']
                selected=ep
                torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},path)
            if ep in (round(15*.65),round(15*.85)):
                for group in opt.param_groups:
                    group['lr']*=.45
            print(seed,ep,round(stats['move_nll'],5),round(stats['top1'],5),round(time.monotonic()-t,1),flush=True)
        net.load_state_dict(torch.load(path,map_location=device,weights_only=True))
        stats=summarize(predict(net,x,torch.tensor(test,device=device)),ds,test)
        result=dict(seed=seed,trainable_parameters=sum(p.numel() for p in net.parameters()),
                    training_rows=len(train_rows),presentations=15*110592,batch=384,updates=steps,
                    selected_epoch=selected,selection='minimum next-action validation negative log likelihood',
                    val_rows=len(val),val_by_epoch=records,test=stats,device=proof,
                    elapsed_seconds=time.monotonic()-t)
        (args.output/f'seed{seed}.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE.parent)
    p.add_argument('--output',type=Path,default=HERE/'results')
    p.add_argument('--device',choices=('mps','cuda','cpu'),default='mps')
    p.add_argument('--seeds',type=int,nargs='+',default=[737,738])
    train(p.parse_args())
