"""Frozen classical 3-head inference. Worker isolation permits using PyTorch in the caller."""
import os
from pathlib import Path
import struct
import subprocess
import sys
import threading
import numpy as np

BASE=Path(__file__).resolve().parent
MODELS=('boosted_baseline_long.ubj','boosted_stage.ubj','boosted_remaining.ubj')
CUBIE_MODELS = tuple('cubie_tree_' + k + '.ubj' for k in ('move','stage','remaining'))

def _serve(directory,family='sticker'):
    import xgboost as xgb
    if family=='cubie':
        from cubie_features import features
    else:
        from boosted_features import features
    models=[]
    for name in (CUBIE_MODELS if family=='cubie' else MODELS):
        model=xgb.Booster();model.load_model(directory/name);model.set_param({'nthread':1});models.append(model)
    prior=np.load(directory/'boosted_prior.npy')
    inp=sys.stdin.buffer;out=sys.stdout.buffer
    out.write(b'READY\n');out.flush()
    while True:
        header=inp.read(4)
        if not header:return
        n=struct.unpack('<I',header)[0]
        if n==0:return
        s=np.frombuffer(inp.read(54*n),dtype=np.uint8).reshape(n,54)
        h=np.frombuffer(inp.read(2*n),dtype=np.uint8).reshape(n,2)
        X=features(s,h)
        pred=models[0].inplace_predict(X,base_margin=prior[h[:,0],h[:,1]])
        stage=models[1].inplace_predict(X)
        cost=models[2].inplace_predict(X)
        result=np.concatenate((np.log(np.clip(pred,1e-12,None)),np.log(np.clip(stage,1e-12,None)),
                               np.maximum(cost,0)[:,None]),axis=1)
        out.write(result.astype('<f4',copy=False).tobytes());out.flush()
class BoostedPolicy:
    def __init__(self,directory,python,family='sticker'):
        if family not in ('cubie','sticker'):
            raise ValueError('Unrecognized feature family')
        self.lock=threading.Lock()
        for name in (*(CUBIE_MODELS if family=='cubie' else MODELS),'boosted_prior.npy'):
            if not (directory/name).is_file():raise FileNotFoundError(directory/name)
        env=os.environ.copy()
        if env.get('TWISTY_XGBOOST_PATH'):
            env['PYTHONPATH']=os.pathsep.join(filter(None,(env['TWISTY_XGBOOST_PATH'],env.get('PYTHONPATH'))))
        self.worker=subprocess.Popen([python,'-u',str(Path(__file__).resolve()),'--serve',str(directory),family],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,env=env)
        if self.worker.stdout.readline()!=b'READY\n':
            self.worker.wait()
            raise RuntimeError('The XGBoost worker could not load its model files or dependencies')
    def predict(self,states,history=None):
        s=np.asarray(states)
        if s.ndim!=2 or s.shape[1]!=54 or s.size and (s.min()<0 or s.max()>5):
            raise ValueError('Expected N by 54 sticker states with colors from 0 through 5')
        h=np.full((len(s),2),27,dtype=np.uint8) if history is None else np.asarray(history)
        if h.shape!=(len(s),2) or h.size and (h.min()<0 or h.max()>27):
            raise ValueError('Expected N by 2 turn histories with 27 for missing turns')
        if not len(s):return np.empty((0,27)),np.empty((0,7)),np.empty(0)
        with self.lock:
            self.worker.stdin.write(struct.pack('<I',len(s))+s.astype('uint8',copy=False).tobytes()+h.astype('uint8',copy=False).tobytes());self.worker.stdin.flush()
            raw=self.worker.stdout.read(35*4*len(s))
        if len(raw)!=35*4*len(s):raise RuntimeError('The XGBoost worker exited during prediction')
        p=np.frombuffer(raw,dtype='<f4').reshape(len(s),35)
        return p[:,:27],p[:,27:34],p[:,34]
    def close(self):
        with self.lock:
            if self.worker.poll() is None:
                self.worker.stdin.write(struct.pack('<I',0));self.worker.stdin.flush();self.worker.stdin.close()
                self.worker.stdout.close();self.worker.wait()
    def __enter__(self):
        return self
    def __exit__(self,*args):
        self.close()
def load_boosted_policy(model_dir=None,python=None,family='sticker'):
    return BoostedPolicy(Path(model_dir) if model_dir is not None else BASE/'checkpoints',python or sys.executable,family)
if __name__=='__main__':
    if len(sys.argv) not in (3,4) or sys.argv[1]!='--serve':raise SystemExit('Use load_boosted_policy()')
    _serve(Path(sys.argv[2]),sys.argv[3] if len(sys.argv)>3 else 'sticker')
