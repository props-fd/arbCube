"""Audit the stored MLP results, input-feature parity and complete returned plans."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from flat_policy import encode

HERE=Path(__file__).resolve().parent


def main(args):
    root=args.root.resolve()
    sys.path[:0]=[str(root/'model'),str(root/'solver')]
    from cubie_policy import CubiePolicy, geometry
    from train import read
    from verify_outputs import inspect

    ds=read(root/'data/human_states.npz')
    board=ds['state'][::1137]
    model=CubiePolicy()
    colors,centers=model.encode(board)
    match=colors==model.goal_faces
    codes=(colors[:,:,0]*6+colors[:,:,1])*6+colors[:,:,2]
    c,e=model.pairs.T
    left=colors[:,c].gather(2,model.corner_axes.expand(len(board),-1,-1))
    right=colors[:,e].gather(2,model.edge_axes.expand(len(board),-1,-1))
    quality=torch.cat((left==right,match[:,c].all(-1,keepdim=True),match[:,e].all(-1,keepdim=True)),-1)
    graph=(codes,colors.flatten(1),match.flatten(1),quality.flatten(1),centers)
    for orig,flat in zip(graph,encode(board.numpy(),geometry)):
        np.testing.assert_array_equal(orig.numpy(),flat)
    comparison=json.loads((args.output/'comparison.json').read_text())
    with np.load(args.output/'decision_audit.npz') as saved:
        np.testing.assert_array_equal(saved['rows'],np.flatnonzero(ds['split'].numpy()==2))
        for label,mask in [('all',np.ones(len(saved['rows']),bool)),('novel_direct',saved['direct_novel'])]:
            stats=comparison['subsets'][label]
            for name,vals in stats['metrics'].items():
                assert np.isclose(saved[name][mask].mean(),vals['top1'])
    refs={i['id']:i for i in json.loads((root/'joint_opening/results/additional_per_start.json').read_text())}
    paths={}
    with (args.output/'opening_plans.jsonl').open() as stream:
        for r in map(json.loads,stream):
            assert inspect(r)
            paths.setdefault(r['id'],[]).append((r['rank'],r['cross'],r['opening']))
    assert set(paths)==set(refs)
    matches=[]
    for key,rows in paths.items():
        assert [rank for rank,_,_ in rows]==[1,2,3]
        selections=[['URFDLB'.index(c),m] for _,c,m in rows]
        assert len(set((c,m) for _,c,m in rows))==3
        truth=refs[key]['joint_votes'][0]
        matches.append((truth in selections[:1],truth in selections))
    opening=json.loads((args.output/'opening.json').read_text())
    mlp=opening['full_plan']['models']['mlp']
    np.testing.assert_allclose(np.mean(matches,axis=0),[mlp['joint_top1'][0],mlp['joint_top3'][0]])
    print(f'{len(board)} feature parity checks, {len(paths)} starts and {sum(len(v) for v in paths.values())} independently replayed plans.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE.parent)
    p.add_argument('--output',type=Path,default=HERE/'results')
    main(p.parse_args())
