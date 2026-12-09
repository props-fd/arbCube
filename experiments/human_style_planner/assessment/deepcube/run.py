"""Generate same-scramble DeepCubeA candidate paths with a bounded CPU search."""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'official'))
sys.path.insert(0,str(HERE.parent))
from environments.cube3 import Cube3
from search_methods.astar import AStar,get_path
from trajectory import ids, rollout, BOARD


def merged(seq):
    out=[]
    for a in seq:
        if out and out[-1]//3 == a//3:
            total=(out.pop()%3+a%3+2)%4
            if total:
                out.append(3*(a//3)+total-1)
        else:
            out.append(a)
    return out


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scrambles',type=Path); parser.add_argument('weights',type=Path)
    parser.add_argument('output',type=Path); parser.add_argument('--weight',type=float,default=.05)
    parser.add_argument('--batch',type=int,default=8); parser.add_argument('--budget',type=float,default=1.8)
    parser.add_argument('--limit',type=int,default=120);parser.add_argument('--offset',type=int,default=0)
    parser.add_argument('--threads',type=int,default=1);parser.add_argument('--stride',type=int,default=1)
    a=parser.parse_args()
    if not hasattr(np,'float'): np.float=float
    torch.set_num_threads(a.threads)
    cube=Cube3();net=cube.get_nnet_model()
    weights=torch.load(a.weights,map_location='cpu',weights_only=True)
    net.load_state_dict({k.removeprefix('module.'):v for k,v in weights.items()});net.eval()
    @torch.inference_mode()
    def h(states):
        return net(torch.as_tensor(cube.state_to_nnet_input(states)[0])).numpy().ravel().clip(0,None)
    rows=list(map(json.loads,a.scrambles.read_text().splitlines()))[:a.limit]
    done={r['id'] for r in map(json.loads,a.output.read_text().splitlines())} if a.output.exists() else set()
    with a.output.open('a') as f:
        for r in rows[a.offset::a.stride]:
            if r['id'] in done:continue
            before=time.perf_counter()
            state=cube.generate_goal_states(1)[0]
            for m in r['scramble_moves']:
                face,power=divmod(m,3)
                act=cube.moves.index('URFDLB'[face]+('-1' if power==2 else '1'))
                for _ in range(2 if power==1 else 1):state=cube.next_state([state],act)[0][0]
            tree=AStar([state],cube,h,[a.weight])
            while not tree.get_goal_nodes(0) and time.perf_counter()-before<a.budget:
                tree.step(h,a.batch)
            solution=None
            if tree.get_goal_nodes(0):
                path=get_path(tree.get_goal_node_smallest_path_cost(0))[1]
                alg=[cube.moves[i][0]+("'" if cube.moves[i].endswith('-1') else '') for i in path]
                solution=merged(ids(alg))
                if not np.array_equal(rollout(r['scramble_moves'],solution)[-1],BOARD.goal_color):
                    raise ValueError('Solver output failed independent replay')
            result=dict(id=r['id'],competition_id=r.get('competition_id'),method='deepcube',moves=solution,
                        seconds=time.perf_counter()-before,generated_nodes=int(tree.get_num_nodes_generated(0)),
                        budget=a.budget,weight=a.weight,batch=a.batch)
            f.write(json.dumps(result)+'\n');f.flush()


if __name__=='__main__':main()
