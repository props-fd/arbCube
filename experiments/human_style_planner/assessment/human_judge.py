"""A human-only likelihood evaluator kept independent of the planning policy.

The judge sees complete canonical face-turn paths from its own athlete fold.
It uses recent turns and position-specific pooled graph features. Planner
checkpoints, machine paths and search decisions are never used for training.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from trajectory import BOARD, rollout


def canonical(actions):
    """Trace view changes, then merge adjacent turns of one physical face into HTM."""
    orientations=list(range(6))
    normals=BOARD.normal[::9]
    rotations=[]
    for axis in normals[[1,0,2]]:
        dest=[next(i for i,x in enumerate(normals) if np.array_equal(x,np.cross(n,axis)+np.dot(n,axis)*axis)) for n in normals]
        rotations.append(np.argsort(dest))
    moves=[]
    for a in actions:
        face,pow_id=divmod(a,3)
        if face>=6:
            for _ in range(pow_id+1):
                orientations=[orientations[i] for i in rotations[face-6]]
            continue
        f=orientations[face]
        if moves and moves[-1]//3==f:
            total=(moves.pop()%3+pow_id+2)%4
            if total:moves.append(3*f+total-1)
        else:moves.append(3*f+pow_id)
    return moves


def examples(scramble,turns):
    path=rollout(scramble,turns)
    if len(turns)==0 or not np.array_equal(path[-1],BOARD.goal_color):
        raise ValueError('Incomplete evaluation trajectory')
    recent=[18,18,*turns]
    return path[:-1],np.stack((recent[:-2],recent[1:-1]),axis=1),np.asarray(turns)


class StyleEvaluator(nn.Module):
    def __init__(self,width=16):
        super().__init__()
        A=np.zeros((2,54,54),np.float32)
        A[BOARD.edge_type,BOARD.edge_index[0],BOARD.edge_index[1]]=1
        A/=np.maximum(1,A.sum(-1,keepdims=True))
        self.register_buffer('A',torch.from_numpy(A))
        self.register_buffer('goal',torch.from_numpy(BOARD.goal_color).long())
        self.register_buffer('geo',torch.from_numpy(np.concatenate([BOARD.position,BOARD.normal],1)).float())
        self.project=nn.Linear(19,width)
        self.layer=nn.ModuleList([nn.Linear(3*width,width) for _ in range(2)])
        self.head=nn.Sequential(nn.Linear(7*width+38,64),nn.ReLU(),nn.Linear(64,18))

    def forward(self,state,history):
        colors=F.one_hot(state,6).float()
        goal=F.one_hot(self.goal,6).expand(len(state),-1,-1)
        shape=self.geo.expand(len(state),-1,-1)
        h=F.relu(self.project(torch.cat([colors,goal,(state==self.goal).unsqueeze(-1),shape],-1)))
        for layer in self.layer:
            h=h+F.relu(layer(torch.cat([h,self.A[0]@h,self.A[1]@h],-1)))
        byface=h.reshape(len(state),6,9,-1).mean(2).flatten(1)
        return self.head(torch.cat([byface,h.amax(1),F.one_hot(history,19).float().flatten(1)],1))


def combine(sequences):
    return tuple(torch.from_numpy(np.concatenate([s[i] for s in sequences])).long() for i in range(3))


def score(model, scramble, moves):
    x,h,y=combine([examples(scramble,moves)])
    with torch.inference_mode():
        return -float(F.cross_entropy(model(x,h),y))


def load(path):
    model=StyleEvaluator()
    model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
    return model.eval()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data',type=Path);parser.add_argument('out',type=Path)
    a=parser.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(418);torch.set_num_threads(2)
    groups={'fit':[],'valid':[]}
    with gzip.open(a.data,'rt') as f:
        for row in map(json.loads,f):
            if row['split_id']!=3:continue
            key=row.get('athlete_key') or row.get('athlete') or row.get('solver') or row.get('wca_id')
            if not key:raise ValueError('Missing human identity for evaluator calibration')
            b=int.from_bytes(hashlib.sha256(('frozen-evaluator|'+str(key)).encode()).digest()[:4],'big')%6
            groups['valid' if b==0 else 'fit'].append((key,row))
    # A small number of human athletes can dominate coverage. Every case still contributes equally per turn.
    data={k:combine([examples(r['scramble_moves'],canonical(r['actions'])) for _,r in records])
          for k,records in groups.items()}
    x,h,y=data['fit']; vx,vh,vy=data['valid']
    net=StyleEvaluator();opt=torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.002)
    best=float('inf');curve=[]
    for epoch in range(8):
        net.train()
        for ix in torch.randperm(len(y)).split(192):
            loss=F.cross_entropy(net(x[ix],h[ix]),y[ix])
            opt.zero_grad();loss.backward();opt.step()
        net.eval()
        with torch.no_grad():
            nll=sum(F.cross_entropy(net(vx[i],vh[i]),vy[i],reduction='sum').item() for i in torch.arange(len(vy)).split(256))/len(vy)
        curve.append(nll)
        if nll<best:
            best=nll;torch.save(net.state_dict(),a.out/'style_judge.pt')
    stats={k:dict(solves=len(v),people=len({name for name,_ in v}),turns=len(data[k][2])) for k,v in groups.items()}
    stats['val_nll_by_epoch']=curve
    (a.out/'judge_training.json').write_text(json.dumps(stats,indent=2))
    print(stats,flush=True)


if __name__=='__main__':main()
