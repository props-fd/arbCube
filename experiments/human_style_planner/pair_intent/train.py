"""Predict which unsolved pair a speedcuber completes next from past and present observations."""
import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
METHODS = ('flat', 'shared', 'rewired', 'graph')


def inputs(raw, available):
    raw = raw.long()
    tracks = raw[..., :6].reshape(*raw.shape[:2], 3, 2)
    nodes = F.one_hot(tracks, 24).transpose(2, 3).flatten(-2).float()
    grip = F.one_hot(raw[..., 6:12], 6).flatten(-2)
    slot = torch.eye(4, device=raw.device).expand(len(raw), -1, -1)
    extra = torch.cat([grip, raw[..., 12:15] / 6, raw[..., 15:], slot,
                       available.sum(1)[:, None, None].expand(-1, 4, 1) / 4], -1)
    return nodes, extra, available


def dense(a, b):
    return nn.Sequential(nn.Linear(a, b), nn.LayerNorm(b), nn.SiLU())


class PairChoice(nn.Module):
    def __init__(self, kind):
        super().__init__()
        self.kind = kind
        if kind == 'flat':
            self.flat = nn.Sequential(dense(4*(144+48), 84), nn.Dropout(.12), dense(84, 64), nn.Linear(64, 4))
        elif kind == 'shared':
            self.shared = nn.Sequential(dense(144+48, 103), nn.Dropout(.12), dense(103, 36))
            self.out = nn.Linear(72, 1)
        else:
            self.corner = dense(72, 46)
            self.edge = dense(72, 46)
            self.message = dense(92, 46)
            self.update_corner = nn.Linear(46, 46)
            self.update_edge = nn.Linear(46, 46)
            self.read = nn.Sequential(dense(92+48, 64), nn.Dropout(.12), dense(64, 36))
            self.out = nn.Linear(72, 1)

    def forward(self, nodes, extra, mask):
        if self.kind == 'flat':
            scores = self.flat(torch.cat([nodes.flatten(2), extra], -1).flatten(1))
        else:
            if self.kind == 'shared':
                h = self.shared(torch.cat([nodes.flatten(2), extra], -1))
            else:
                corner = self.corner(nodes[:,:,0])
                edge = self.edge(nodes[:,:,1])
                neighbor = torch.roll(edge, 1, dims=1) if self.kind == 'rewired' else edge
                message = self.message(torch.cat([corner, neighbor], -1))
                corner = corner + F.silu(self.update_corner(message))
                edge = edge + F.silu(self.update_edge(torch.roll(message,-1,dims=1) if self.kind=='rewired' else message))
                h = self.read(torch.cat([corner, edge, extra], -1))
            pooled = (h * mask[...,None]).sum(1) / mask.sum(1,keepdim=True)
            scores = self.out(torch.cat([h, pooled[:,None].expand_as(h)], -1)).squeeze(-1)
        return scores.masked_fill(~mask, -1e5)


def train_arm(kind, data, labels, folds, seed, device, epochs, out):
    torch.manual_seed(seed)
    model = PairChoice(kind).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=.0014, weight_decay=.004)
    ix_train, ix_val, ix_test = [np.flatnonzero(folds==v) for v in (0,1,2)]
    rng = np.random.default_rng(seed)
    best = np.inf
    curves = []
    grads = None
    def predict(indices):
        model.eval()
        with torch.inference_mode():
            blocks = [model(*(a[ix] for a in data)) for ix in np.array_split(indices, max(1,(len(indices)+511)//512))]
            return torch.cat(blocks)
    for ep in range(epochs):
        model.train()
        perm = rng.permutation(ix_train)
        for begin in range(0,len(perm),256):
            idx = perm[begin:begin+256]
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(*(a[idx] for a in data)), labels[idx])
            loss.backward()
            if grads is None:
                grads = str(next(p for p in model.parameters() if p.grad is not None).grad.device)
            nn.utils.clip_grad_norm_(model.parameters(), 3)
            opt.step()
        if ep+1 in (10, 18):
            for group in opt.param_groups:
                group['lr'] *= .5
        val = F.cross_entropy(predict(ix_val), labels[ix_val]).item()
        curves.append(val)
        if val < best:
            best = val
            best_ep = ep+1
            best_state = copy.deepcopy({k:v.detach().cpu() for k,v in model.state_dict().items()})
    model.load_state_dict(best_state)
    torch.save({'kind':kind, 'seed':seed, 'weights':best_state}, out / f'{kind}_{seed}.pt')
    print(kind, seed, best_ep, round(best,4), flush=True)
    return predict(ix_test).softmax(1).cpu().numpy(), dict(epochs=epochs, best_epoch=best_ep, val_logloss=curves,
                 parameters=sum(p.numel() for p in model.parameters()),gradient_device=grads,
                 optimizer_device=str(next(iter(opt.state.values()))['exp_avg'].device),
                 optimizer_updates=epochs*((len(ix_train)+255)//256))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=HERE/'results')
    parser.add_argument('--device', choices=['cuda','mps','cpu'], default='cpu')
    parser.add_argument('--epochs', type=int, default=24)
    parser.add_argument('--seeds', nargs='+', type=int, default=[51, 224])
    parser.add_argument('--arms', nargs='+', choices=METHODS, default=list(METHODS))
    args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    d = np.load(args.data)
    torch.set_num_threads(2)
    device = torch.device(args.device)
    data = inputs(torch.as_tensor(d['features'],device=device), torch.as_tensor(d['available'], device=device))
    y = torch.as_tensor(d['label'],device=device)
    for kind in args.arms:
        for seed in args.seeds:
            post, result = train_arm(kind, data, y, d['split'], seed, device, args.epochs, args.out)
            rec=dict(device=str(device),name=torch.cuda.get_device_name(0) if device.type=='cuda' else str(device), **result)
            (args.out / f'{kind}_{seed}.json').write_text(json.dumps(rec, indent=2)+'\n')
            np.save(args.out / f'{kind}_{seed}.npy', post)


if __name__ == '__main__':
    main()
