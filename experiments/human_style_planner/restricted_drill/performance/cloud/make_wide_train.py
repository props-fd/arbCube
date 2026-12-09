"""Scale the six-piece graph and its two controls to additional distinct deep boards."""
from pathlib import Path
import argparse
import json
import hashlib
import inspect
import tarfile
import shutil
import numpy as np
from make_job import entry
def main(a):
    import sys
    sys.path.insert(0,str(a.src.resolve()))
    from deep_prepare import prepare
    a.out.mkdir(exist_ok=True,parents=True)
    stage=a.out/'stage';(stage/'big').mkdir(exist_ok=True,parents=True)
    prepare(a.new,stage/'extra.npz',3)
    old=np.load(a.src/'big/far_train.npz');extra=np.load(stage/'extra.npz')
    for k in ('x','y','d','board'):assert k in old and k in extra
    np.savez_compressed(stage/'big/far_train.npz',**{k:np.concatenate([old[k],extra[k]]) for k in ('x','y','d','board')})
    for nm in ('far_validation','far_test','near_validation','near_test','near_train'):shutil.copy2(a.src/'big'/(nm+'.npz'),stage/'big'/(nm+'.npz'))
    shutil.copy2(a.src/'depth_model.py',stage/'depth_model.py')
    shutil.copy2(Path(__file__).resolve().parent/'depth_run_scaled.py',stage/'depth_run.py')
    names=sorted('wide/'+str(f.relative_to(stage)) for f in [stage/'depth_model.py',stage/'depth_run.py',*(stage/'big').glob('*.npz')])
    archive=a.out/'inputs.tar'
    with tarfile.open(archive,'w') as tar:
        for n in names:tar.add(stage/n.removeprefix('wide/'),arcname=n,recursive=False)
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    worker=inspect.getsource(entry).replace('32*1024**2','128*1024**2')
    start=worker.index('    commands=');end=worker.index('    failed=[]',start)
    commands=[('wide_large','wide','depth_run.py',['--data','big','--models','graph','shared','rewired','--epochs','18','--batch','768','--seed','9991'])]
    runner=worker[:start]+'    commands='+repr(commands)+'\n'+worker[end:]+'\nentry('+repr(a.bucket)+','+repr(digest)+','+repr(names)+')\n'
    compile(runner,'<bootstrap>','exec')
    cfg=json.loads(a.spec.read_text());cfg['workerPoolSpecs'][0]['containerSpec']['command']=['python','-u','-c',runner]
    (a.out/'spec.json').write_text(json.dumps(cfg,indent=2));(a.out/'inputs.json').write_text(json.dumps({n:hashlib.sha256((stage/n.removeprefix('wide/')).read_bytes()).hexdigest() for n in names},indent=2))
    print(len(old['board']),len(extra['board']),archive.stat().st_size,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['src','out','new','spec']:p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--bucket',required=True);main(p.parse_args())
