"""Make the curriculum job with the checksum-verified bootstrap shared by the architecture sweep."""
from pathlib import Path
import argparse
import inspect
import tarfile
import hashlib
import json
from make_job import entry
def main(a):
    a.out.mkdir(exist_ok=True,parents=True);files=['depth_model.py','depth_run.py']+['curriculum/'+k+'_'+sp+'.npz' for k in ('near','far') for sp in ('train','validation','test')]
    names=sorted('depth/'+k for k in files)
    with tarfile.open(a.out/'inputs.tar','w') as archive:
        for name in names:archive.add(a.source/name.removeprefix('depth/'),arcname=name,recursive=False)
    inp=a.out/'inputs.tar';digest=hashlib.sha256(inp.read_bytes()).hexdigest()
    commands=[('depth','depth','depth_run.py',['--data','curriculum','--models','graph','shared','rewired','--epochs','18','--batch','768','--seed','8141']),
              ('depth_second','depth','depth_run.py',['--data','curriculum','--models','graph','shared','--epochs','18','--batch','768','--seed','9781'])]
    source=inspect.getsource(entry)
    start=source.index('    commands=');stop=source.index('    failed=[]',start)
    runner=source[:start]+'    commands='+repr(commands)+'\n'+source[stop:]+'\nentry('+repr(a.bucket)+','+repr(digest)+','+repr(names)+')\n'
    compile(runner,'<bootstrap>','exec')
    base=json.loads(a.base_spec.read_text());base['workerPoolSpecs'][0]['containerSpec']['command']=['python','-u','-c',runner]
    (a.out/'spec.json').write_text(json.dumps(base,indent=2))
    (a.out/'inputs.json').write_text(json.dumps({n:hashlib.sha256((a.source/n.removeprefix('depth/')).read_bytes()).hexdigest() for n in names},indent=2))
    print(inp.stat().st_size,digest)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--base-spec',type=Path,required=True);p.add_argument('--bucket',required=True);main(p.parse_args())
