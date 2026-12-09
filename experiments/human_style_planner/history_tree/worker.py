"""Five-board, identity-indexed tabular features. This worker imports XGBoost in isolation."""
import argparse
import json
from pathlib import Path
import struct
import sys
import time

import numpy as np
import xgboost as xgb


class BoardFeatures:
    def __init__(self, root):
        root = Path(root)
        sys.path.insert(0, str(root / "model"))
        sys.path.insert(0, str(root / "data"))
        from cube_graph import P, GOAL, PERMS
        from cubie_features import features
        self.cubie_features = features
        locations = [p for p in sorted(set(map(tuple, P))) if np.count_nonzero(p) >= 2]
        locations.sort(key=np.count_nonzero)
        groups = [np.flatnonzero((P == p).all(1)).tolist() for p in locations]
        self.groups = np.array([g + g[-1:]*(3-len(g)) for g in groups])
        solved_ids = self.color_mask(GOAL[self.groups])
        self.id_lookup = np.full(64, 255, dtype=np.uint8)
        self.id_lookup[solved_ids] = np.arange(20)
        assert len(np.unique(solved_ids)) == 20
        self.inverse = np.concatenate([np.argsort(PERMS, axis=1), np.arange(54)[None,:]]).astype(np.uint8)
        self.tree = xgb.Booster()
        self.tree.load_model(root/"model/checkpoints/cubie_tree_move.ubj")
        self.tree.set_param({"nthread":2})
        self.prior = np.load(root/"model/checkpoints/boosted_prior.npy")

    @staticmethod
    def color_mask(colors):
        return np.bitwise_or.reduce(1 << colors, axis=-1)

    def features(self, state, history):
        if history.ndim!=2 or history.shape[1]!=10:
            raise ValueError("Expected exactly ten chronological action columns")
        pieces = self.cubie_features(state,history[:,-2:])
        prior = self.prior[history[:,-2],history[:,-1]]
        base = self.tree.inplace_predict(pieces,base_margin=prior,predict_type="margin")
        frames = []
        current = state
        for lag in range(5):
            colors = current[:,self.groups]
            ids = self.id_lookup[self.color_mask(colors)]
            loc = ids.argsort(1).astype(np.uint8)
            if np.any(np.take_along_axis(ids,loc,axis=1) != np.arange(20)):
                raise ValueError("Input does not contain the 20 distinct legal pieces")
            oriented = np.take_along_axis(colors,loc[:,:,None],axis=1).reshape(len(current),60)
            frames.extend([loc, oriented, current[:,4::9]])
            if lag < 4:
                current = np.take_along_axis(current,self.inverse[history[:,-1-lag]],axis=1)
        return np.column_stack([history,*frames]), base

    def matrix(self, state, history):
        out = [self.features(state[lo:lo+2048],history[lo:lo+2048]) for lo in range(0,len(state),2048)]
        return tuple(np.concatenate(v) for v in zip(*out))


def histories(actions, solves):
    i = np.arange(len(actions))
    boundaries = np.r_[True, solves[1:]!=solves[:-1]]
    assert boundaries.sum() == len(np.unique(solves))
    pos = i-np.maximum.accumulate(np.where(boundaries,i,0))
    hist = np.full((len(i),10),27,dtype=np.uint8)
    for lag in range(1,11):
        valid = pos>=lag
        hist[valid,-lag] = actions[i[valid]-lag]
    return hist, pos


def train(root, output):
    start=time.monotonic()
    output.mkdir(exist_ok=True, parents=True)
    with np.load(root/"data/human_states.npz") as d:
        state,split,action,solve = [d[k] for k in ("state","split","move","solve_id")]
    all_h,pos=histories(action,solve)
    train=np.flatnonzero(split==0)
    valid=np.sort(np.random.default_rng(2240926).choice(np.flatnonzero(split==1),16384,replace=False))
    test=np.flatnonzero(split==2)
    encoder=BoardFeatures(root)
    sample=np.flatnonzero(pos>=4)[::97]
    r=state[sample].copy()
    for lag in range(1,5):
        r=np.take_along_axis(r,encoder.inverse[all_h[sample,-lag]],axis=1)
        np.testing.assert_array_equal(r,state[sample-lag])
    print("Verified replay on",len(sample),"four-step histories",flush=True)
    grids, bases = [], []
    for rows in (train,valid):
        X,base=encoder.matrix(state[rows],all_h[rows])
        d=xgb.QuantileDMatrix(X,label=action[rows],base_margin=base,nthread=2,max_bin=32,ref=grids[0] if grids else None)
        grids.append(d)
        bases.append(base)
        print("features",X.shape,flush=True)
        del X
    cfg=dict(objective="multi:softprob",num_class=27,max_depth=5,eta=.12,subsample=.85,
             colsample_bytree=.8,nthread=2,tree_method="hist",max_bin=32,seed=22410,eval_metric="mlogloss")
    curve={}
    boost=xgb.train(cfg,grids[0],num_boost_round=160,evals=[(grids[1],"validation")],
                    evals_result=curve,early_stopping_rounds=12,verbose_eval=20)
    boost=boost[:boost.best_iteration+1]
    boost.save_model(output/"history_tree.ubj")
    result={}
    for name,rows in (("valid",valid),("test",test)):
        xs,base=encoder.matrix(state[rows],all_h[rows])
        weight=boost.inplace_predict(xs,base_margin=base,predict_type="margin")
        result.update({name+"_rows":rows,name+"_base":base,name+"_extended":weight})
    np.savez(output/"temporary_predictions.npz",**result)
    config=dict(rounds=boost.num_boosted_rounds(),n_features=grids[0].num_col(),config=cfg,validation_curve=curve,
                training_rows=len(train),validation_rows=len(valid),test_rows=len(test),audit_histories=len(sample),
                runtime_seconds=time.monotonic()-start)
    (output/"fit.json").write_text(json.dumps(config,indent=2)+"\n")
    print(config["rounds"],"rounds,",int(config["runtime_seconds"]),"seconds.",flush=True)


def serve(root,output):
    encoder=BoardFeatures(root)
    tree=xgb.Booster()
    tree.load_model(output/"history_tree.ubj")
    tree.set_param({"nthread":1})
    stream=sys.stdin.buffer
    ret=sys.stdout.buffer
    ret.write(b"READY\n")
    ret.flush()
    while True:
        head=stream.read(4)
        if not head:
            break
        n=struct.unpack("<I",head)[0]
        if not n:
            break
        board=np.frombuffer(stream.read(n*54),dtype=np.uint8).reshape(n,54)
        hist=np.frombuffer(stream.read(n*10),dtype=np.uint8).reshape(n,10)
        xs,base=encoder.matrix(board,hist)
        weight=tree.inplace_predict(xs,base_margin=base,predict_type="margin")
        ret.write(np.column_stack([base,weight]).astype("<f4",copy=False).tobytes())
        ret.flush()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--serve",action="store_true")
    args=p.parse_args()
    if args.serve:
        serve(args.root,args.output)
    else:
        train(args.root,args.output)

