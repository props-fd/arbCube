"""Replace only the frozen move-policy ensemble in the joint-opening planner."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from flat_policy import FlatPieceMLP, encode

HERE=Path(__file__).resolve().parent


class DenseEnsemble(torch.nn.Module):
    def __init__(self,weights,geometry):
        super().__init__()
        self.geometry=geometry
        self.members=torch.nn.ModuleList([FlatPieceMLP(),FlatPieceMLP()])
        for net,seed in zip(self.members,[737,738]):
            net.load_state_dict(torch.load(weights/f'seed{seed}.pt',map_location='cpu',weights_only=True))
        self.fraction=json.loads((weights/'comparison.json').read_text())['settings']['mlp']['seed738_fraction']
        self.eval()

    def forward(self,state,history):
        x=[torch.from_numpy(v) for v in encode(state.numpy(),self.geometry)]
        p,q=(net(*x,history)[0].softmax(1) for net in self.members)
        return ((1-self.fraction)*p+self.fraction*q).clamp_min(1e-30).log(),


def features(joint,rows,net):
    boards=np.stack([joint.apply(joint.GOAL,r['scramble_moves']) for r in rows])
    return np.concatenate((joint.geometry([r['scramble_moves'] for r in rows]),joint.grip_features(net,boards)),-1)


def main(args):
    root=args.root.resolve()
    sys.path[:0]=[str(root/'joint_opening'),str(root/'model')]
    import joint
    from cubie_policy import geometry
    torch.set_num_threads(1)
    dense=DenseEnsemble(args.output,geometry)
    if args.solve is not None:
        moves=list(joint.parse(args.solve))
        if np.array_equal(joint.apply(joint.GOAL,moves),joint.GOAL):
            print('[]')
            return
        fitted=json.loads((args.output/'opening_weights.json').read_text())
        scores=features(joint,[dict(scramble_moves=moves)],dense)[0]@np.asarray(fitted['weights'],np.float32)
        oracle=joint.CrossOracle()
        try:
            print(json.dumps(joint.rank_plans(joint.pool_for_start(moves,oracle),scores,args.k)))
        finally:
            oracle.close()
        return
    fold=joint.groups()
    train,val,test=(fold[k] for k in ('train','validation','test'))
    fitted=joint.fit(features(joint,train+val,dense),train,val)
    (args.output/'opening_weights.json').write_text(json.dumps(fitted,indent=2)+'\n')
    scores=features(joint,test,dense)@np.asarray(fitted['weights'],np.float32)
    graph_joint=json.loads((root/'joint_opening/results/weights.json').read_text())['graph']
    g=joint.geometry([r['scramble_moves'] for r in test])
    ref=joint.fitted_scores('graph',test,g,graph_joint)
    direct=joint.compare({a:joint.action_metrics(log,test) for a,log in [('graph',ref),('mlp',scores)]},
                         [r['athlete'] for r in test])
    print('Direct rankings scored',flush=True)
    table=json.loads((root/'joint_opening/results/additional_per_start.json').read_text())
    by_id={r['id']:i for i,r in enumerate(test)}
    people=[]
    pairs={k:[] for k in ['mlp','graph','trees','distance','rewired']}
    truths=[]
    n=0
    oracle=joint.CrossOracle()
    try:
        with (args.output/'opening_plans.jsonl').open('w') as stream:
            for row in table:
                i=by_id[row['id']]
                case=test[i]
                pool=joint.pool_for_start(case['scramble_moves'],oracle)
                assert len(pool)==row['n_candidates']
                n+=len(pool)
                people.append(case['athlete'])
                truths.append(row['joint_votes'][0])
                assert row['joint_votes'][0]==[case['color'],case['first']]
                for tag,r in [('mlp',scores),('graph',ref)]:
                    picked=joint.rank_plans(pool,r[i])
                    choices=[[joint.FACES.index(p['cross']),p['opening']] for p in picked]
                    if tag=='graph':
                        assert choices==row['methods']['graph']
                    else:
                        pairs['mlp'].append(choices)
                        for rank,p in enumerate(picked,1):
                            stream.write(json.dumps({'id':row['id'],'rank':rank,'method':tag,**p},separators=(',',':'))+'\n')
                for arm in row['methods']:
                    pairs[arm].append(row['methods'][arm])
    finally:
        oracle.close()
    v={arm:{f'joint_top{k}':np.array([gold in choices[:k] for gold,choices in zip(truths,rows)],float)
            for k in (1,3)} for arm,rows in pairs.items()}
    people=np.asarray(people)
    names,counts=np.unique(people,return_counts=True)
    kept=people!=names[np.argmax(counts)]
    comparison=joint.compare(v,people)
    sensitivity=joint.compare({a:{k:z[kept] for k,z in arm.items()} for a,arm in v.items()},people[kept])
    equal=joint.compare({a:{k:np.array([z[people==who].mean() for who in names]) for k,z in arm.items()}
                         for a,arm in v.items()},names)
    result=dict(direct=direct,full_plan=comparison,exclude_largest_athlete=sensitivity,
                equal_weight_per_athlete=equal,replayed_candidate_plans=n,starts=len(table),athletes=len(names))
    (args.output/'opening.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Full-plan graph versus MLP:',comparison['graph_minus']['mlp'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE.parent)
    p.add_argument('--output',type=Path,default=HERE/'results')
    p.add_argument('--solve',help='Generate complete plans from the fitted dense baseline')
    p.add_argument('--k',type=int,choices=(1,3),default=3)
    main(p.parse_args())
