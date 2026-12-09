"""Choose a classical cross, use a trained classifier to select a pair, and solve the entire scramble."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import torch
from completions import ARMS, digest, finish, legal_pairs, targets

HERE=Path(__file__).resolve().parent


class Solver:
    """Solve new scrambles using the post-cross model with the initial white-up, green-front grip."""
    def __init__(self, root, weights, method):
        self.root=Path(root).resolve()
        self.method=method
        self.weights=Path(weights)
        sys.path[:0]=[str(self.root/'pair_intent'),str(self.root/'solver'),str(self.root/'cross_search'),str(self.root)]
        from data import cube_graph as cg
        import cube,planner,dataset
        from cross_paths import candidates
        self.dataset=dataset
        self.cg=cg
        self.cube=cube
        self.planner=planner
        self.candidates=candidates
        self.dist=dataset.pair_distances()[0]
        self.oracle=planner.Oracle()
        if method in ('graph','flat'):
            spec=importlib.util.spec_from_file_location('pair_intent_train',self.root/'pair_intent/train.py')
            mod=importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self.transform=mod.inputs
            self.networks=[]
            for seed in (51,224):
                ck=torch.load(self.weights/f'{method}_{seed}.pt',map_location='cpu',weights_only=True)
                net=mod.PairChoice(method)
                net.load_state_dict(ck['weights'])
                self.networks.append(net.eval())
        elif method=='boosted':
            import joblib
            from classical import scores,tree_features
            self.tree=joblib.load(self.weights/'boosted.joblib')
            self.tree_features=tree_features
            self.tree_scores=scores
        elif method!='distance':
            raise ValueError(method)

    @torch.inference_mode()
    def probabilities(self, board, cross, grip):
        # At the cross boundary the before and current board coincide. Training observed=0 uses the same encoding.
        cube,cg=self.cube,self.cg
        mask=np.asarray([~np.asarray(cube.facts(board,cross)[1])])
        if not mask.any():
            return mask[0].astype(float)
        values=[]
        for idx,q in enumerate(self.dataset.SLOT_SPINS):
            normalized=self.dataset.turned_pose(board,cross,q)
            c,e=self.dataset.piece_codes(normalized)
            rot,palette=cube.ALIGN[cross]
            roles=np.argsort(cg.GOAL[q][4::9])[palette[grip]]
            steps=int(self.dist[c,e])
            assert bool(steps)==bool(mask[0,idx])
            values.append([c,e,c,e,c,e,*roles,steps,steps,steps,0,0,0,0])
        features=np.asarray([values],dtype=np.uint8)
        if self.method in ('graph','flat'):
            data=self.transform(torch.as_tensor(features),torch.as_tensor(mask))
            return torch.stack([net(*data).softmax(1) for net in self.networks]).mean(0)[0].numpy()
        if self.method=='distance':
            dist=features[0,:,14]
            tied=mask[0]&(dist==dist[mask[0]].min())
            return tied/tied.sum()
        return self.tree_scores(self.tree,self.tree_features(features,mask),mask)[0]

    def solve(self,scramble, compare_candidates=False):
        cube=self.cube
        start=cube.apply(cube.GOAL,scramble)
        if np.array_equal(start,cube.GOAL):
            return dict(scramble_notation=cube.display(scramble),full_notation='',moves=[],verified=True,
                        method=self.method,reason='Input is solved.')
        # Exact shortest path for each cross color. Ties prefer fixed face order then lexicographic moves.
        paths=[(path,i) for i,face in enumerate(cube.FACES) for path in self.candidates(scramble,face)]
        moves,i=min(paths,key=lambda p:(len(p[0]),p[1],p[0]))
        cross=cube.FACES[i]
        boundary=cube.apply(start,moves)
        assert cube.facts(boundary,cross)[0]
        path=list(scramble)+list(moves)
        candidate_rows=[]
        if all(cube.facts(boundary,cross)[1]):
            branches={-1:self.planner.Branch(cross,boundary,(),[])}
            for kind in ('oll','pll'):
                branch=branches[-1]
                if self.planner.skipped(kind,branch):
                    continue
                options=self.oracle.many([dict(kind=kind,cross=cross,path=path+list(branch.moves),width=2)])[0]
                for seq in sorted({tuple(q['moves']) for q in options},key=lambda t:(len(t),t)):
                    end=cube.apply(branch.state,seq)
                    stage=self.planner.build_stage(kind,branch.state,end,cross,seq)
                    if stage is not None:
                        branches[-1]=self.planner.Branch(cross,end,branch.moves+seq,branch.stages+[stage])
                        break
                else:
                    raise RuntimeError('Could not complete '+kind)
            b=branches[-1]
            assert np.array_equal(b.state,cube.GOAL)
            target=None
            suffix=list(b.moves)
            stage_steps=b.stages
            probs=None
        else:
            probs=self.probabilities(boundary,cross,np.arange(6))
            branches=legal_pairs(boundary,path,cross,self.oracle,cube,self.planner)
            if not branches:
                raise ValueError('No legal single-target macro available on this board.')
            key=cube.display(scramble)
            target=min(branches,key=lambda j:(-probs[j],digest(f'new-pair|{key}|{j}')))
            completed=finish(boundary,path,branches if compare_candidates else {target:branches[target]},self.oracle,cube,self.planner)
            for slot,plan in completed.items():
                first=plan['first_macro']
                assert targets(boundary,cube.apply(boundary,first),cross,cube)==[slot]
                candidate_rows.append(dict(slot=slot,name=cube.pairname(slot,cross),first_macro=first,
                    full_moves=list(moves)+plan['generated_suffix'],score=float(probs[slot])))
            complete=completed[target]
            suffix=complete['generated_suffix']
            stage_steps=[x for x in complete['instructions'] if x['kind']!='rotation']
            assert targets(boundary,cube.apply(boundary,complete['first_macro']),cross,cube)==[target]
        full=list(moves)+suffix
        assert np.array_equal(cube.apply(start,full),cube.GOAL)
        end=cube.apply(start,full)
        stage=self.planner.build_stage('cross',start,boundary,cross,moves)
        steps=self.planner.compile_plan(self.planner.Branch(cross,end,tuple(full),[stage]+stage_steps),start)
        result=dict(method=self.method, verified=True,cross=cross,cross_policy='shortest exact cross over six colors',
                    cross_turns=list(moves), scores=None if probs is None else probs.tolist(),
                    target=None if target is None else cube.pairname(target,cross),moves=full,
                    scramble_notation=cube.display(scramble),full_notation=cube.display(full),
                    instructions=steps)
        if compare_candidates:
            result['candidates']=candidate_rows
        return result

    def close(self):
        self.oracle.close()


def main(args):
    torch.set_num_threads(1)
    weights=args.weights or args.root/'pair_intent/results'
    solver=Solver(args.root,weights,args.method)
    try:
        plans=solver.solve(list(solver.cube.parse(args.scramble)))
    finally:
        solver.close()
    if args.json:
        print(json.dumps(plans))
    else:
        if not plans['moves']:
            print('Already solved.')
            return
        print(f"Cross: {plans['cross']}. First pair: {plans['target'] or 'already complete'}.")
        for s in plans['instructions']:
            print(f"{s['name']}: {s['notation']}")
        print('Full original-frame sequence:',plans['full_notation'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('scramble')
    p.add_argument('--root',type=Path,default=HERE.parent)
    p.add_argument('--method',choices=ARMS,default='graph')
    p.add_argument('--weights',type=Path)
    p.add_argument('--json',action='store_true')
    main(p.parse_args())
