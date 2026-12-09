"""Bundle the three GPU experiments and construct one bounded Vertex custom job."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import tarfile

def entry(bucket_name,digest,names):
    import hashlib
    from pathlib import Path
    import shutil
    import subprocess
    import sys
    import tarfile
    import tempfile
    from google.cloud import storage
    import torch

    print('TRAINING_DEVICE',torch.cuda.get_device_name(0),torch.version.cuda,flush=True)
    bucket=storage.Client().bucket(bucket_name)
    root=Path(tempfile.mkdtemp())
    arc=root/'inputs.tar'
    bucket.blob('input/inputs.tar').download_to_filename(str(arc))
    if hashlib.sha256(arc.read_bytes()).hexdigest()!=digest:
        raise RuntimeError('Input digest mismatch')
    with tarfile.open(arc,'r') as archive:
        files=archive.getmembers()
        if [r.name for r in files]!=names or not all(r.isfile() and r.size<=32*1024**2 for r in files):
            raise ValueError('Unexpected archive')
        for r in files:
            dest=root/r.name
            dest.parent.mkdir(exist_ok=True,parents=True)
            with dest.open('xb') as out,archive.extractfile(r) as src:shutil.copyfileobj(src,out)
    commands=[
        ('mixed','mixed','run.py',['--data','data2','--models','graph','shared','rewired','--epochs','22','--seed','5931','--batch','512','--test']),
        ('macro','macro','train_macro.py',['--models','graph','shared','rewired','--epochs','12','--width','24','--batch','384']),
        ('dual','dual','worker.py',['--models','graph','shared','rewired','--epochs','12','--seed','6743']),
        ('mixed_second','mixed','run.py',['--data','data2','--models','graph','shared','--epochs','22','--seed','8671','--batch','512','--test'])]
    failed=[]
    for label, folder, script, flags in commands:
        print('START_ARM',label,flush=True);result=root/'outputs'/label;result.mkdir(parents=True)
        with (result/'worker.log').open('w') as log:
            p=subprocess.Popen([sys.executable,'-u',script,'--device','cuda','--out',str(result),*flags],
                     cwd=root/folder,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            for line in p.stdout:
                print(label,line,end='',flush=True);log.write(line)
            rc=p.wait()
        for f in sorted(result.iterdir()):
            bucket.blob('result/'+label+'/'+f.name).upload_from_filename(str(f))
        if rc:failed.append(label)
        print('END_ARM',label,rc,flush=True)
    if failed:raise RuntimeError(str(failed))

def main(args):
    args.out.mkdir(exist_ok=True,parents=True)
    sources={}
    for label,source,file_list in [
        ('mixed',args.mixed,['model.py','run.py','data2/schema.json']+['data2/'+s+'.npz' for s in ['train','validation','test']]),
        ('macro',args.macro,['train_macro.py']+['data/'+s+'.npz' for s in ['train','validation','test']]),
        ('dual',args.dual,['dual_model.py','worker.py']+['data/'+s+'.npz' for s in ['train','validation','test']])]:
        for f in file_list:sources[label+'/'+f]=source/f
    archive=args.out/'inputs.tar'
    with tarfile.open(archive,'w') as tar:
        for n,f in sorted(sources.items()):tar.add(f,arcname=n,recursive=False)
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    runner=inspect.getsource(entry)+'\nentry('+repr(args.bucket)+','+repr(digest)+','+repr(sorted(sources))+')\n'
    image='us-docker.pkg.dev/vertex-ai/training/pytorch-gpu.2-4.py310@sha256:db53e742b58d126fae7ca6fdb62997d71acdb1e0d13df5e267fa633f9c2fc40f'
    cfg={'scheduling':{'strategy':'SPOT','disableRetries':True,'timeout':'2700s'},'workerPoolSpecs':[{'replicaCount':1,'machineSpec':{'machineType':'n1-standard-4','acceleratorType':'NVIDIA_TESLA_T4','acceleratorCount':1},'diskSpec':{'bootDiskType':'pd-standard','bootDiskSizeGb':100},'containerSpec':{'imageUri':image,'command':['python','-u','-c',runner]}}]}
    (args.out/'spec.json').write_text(json.dumps(cfg,indent=2))
    (args.out/'inputs.json').write_text(json.dumps({n:hashlib.sha256(f.read_bytes()).hexdigest() for n,f in sorted(sources.items())},indent=2))
    print(archive.stat().st_size,digest)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--bucket',required=True)
    for k in ['mixed','macro','dual','out']:p.add_argument('--'+k,type=Path,required=True)
    main(p.parse_args())
