"""Train and serve the fixed-frame piece-feature Extreme Gradient Boosting control."""
import argparse
import json
import os
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def dependencies():
    worker_path = os.environ.get("TWISTY_XGBOOST_PATH")
    if worker_path:
        sys.path.insert(0,worker_path)
    sys.path.insert(0,str(ROOT/"model"))
    import xgboost as xgb
    from cubie_features import features
    return xgb,features


def fit(path,output):
    xgb,features = dependencies()
    with np.load(path) as data:
        boards,h,y,split=(data[k] for k in ("states","hist","moves","split"))
    train=np.flatnonzero(split==0)
    valid=np.random.default_rng(291).choice(np.flatnonzero(split==1),min(16384,(split==1).sum()),replace=False)
    prior=np.log(np.load(output/"canonical_prior.npy"))
    splits=[]
    for ix in (train,valid):
        X=features(boards[ix],h[ix])
        splits.append(xgb.DMatrix(X,label=y[ix],base_margin=prior[h[ix,0],h[ix,1]],nthread=2))
    params=json.loads((ROOT/"model/boosted_baseline_long.json").read_text())["config"]
    params.update(num_class=18,nthread=2)
    curves={}
    model=xgb.train(params,splits[0],num_boost_round=200,evals=[(splits[1],"validation")],
                    evals_result=curves,early_stopping_rounds=10,verbose_eval=25)
    result={"rounds":model.best_iteration+1,"params":params,"history":curves,"inputs":splits[0].num_col()}
    model=model[:model.best_iteration+1]
    model.save_model(output/"tree.ubj")
    (output/"tree_training.json").write_text(json.dumps(result,indent=2)+"\n")


def serve(output):
    xgb,features = dependencies()
    model=xgb.Booster()
    model.load_model(output/"tree.ubj")
    model.set_param({"nthread":1})
    prior=np.log(np.load(output/"canonical_prior.npy"))
    inp=sys.stdin.buffer
    out=sys.stdout.buffer
    out.write(b"READY\n")
    out.flush()
    while True:
        count=inp.read(4)
        if len(count)!=4:
            return
        n=struct.unpack("<I",count)[0]
        if n==0:
            return
        x=np.frombuffer(inp.read(54*n),dtype=np.uint8).reshape(n,54)
        h=np.frombuffer(inp.read(2*n),dtype=np.uint8).reshape(n,2)
        p=model.inplace_predict(features(x,h),base_margin=prior[h[:,0],h[:,1]])
        out.write(np.log(p.clip(1e-12)).astype("<f4").tobytes())
        out.flush()


class FixedTree:
    def __init__(self,output):
        self.worker=subprocess.Popen([sys.executable,"-B",str(Path(__file__).resolve()),"serve","--output",str(output)],
                                     stdin=subprocess.PIPE,stdout=subprocess.PIPE)
        if self.worker.stdout.readline()!=b"READY\n":
            self.worker.wait()
            raise RuntimeError("Cannot load the fixed-frame tree model.")

    def predict(self,states,history):
        n=len(states)
        if not n:
            return np.empty((0,18),dtype=np.float32)
        self.worker.stdin.write(struct.pack("<I",n)+np.asarray(states,dtype=np.uint8).tobytes()+
                                np.asarray(history[:,-2:],dtype=np.uint8).tobytes())
        self.worker.stdin.flush()
        data=self.worker.stdout.read(18*4*n)
        if len(data)!=18*4*n:
            raise RuntimeError("Tree prediction worker exited early.")
        return np.frombuffer(data,dtype="<f4").reshape(n,18)

    def close(self):
        self.worker.stdin.close()
        self.worker.stdout.close()
        self.worker.wait()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("command",choices=("fit","serve"))
    p.add_argument("--data",type=Path)
    p.add_argument("--output",type=Path,default=HERE/"results")
    args=p.parse_args()
    if args.command=="fit":
        fit(args.data,args.output)
    else:
        serve(args.output)

