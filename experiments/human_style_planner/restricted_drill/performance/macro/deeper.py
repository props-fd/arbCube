"""Compare classical macro lookahead depths on identical splits and a CPU."""
import argparse,ctypes as C,hashlib,json
from pathlib import Path
import subprocess,sys,tempfile,time
import numpy as np
from classical import convert,metrics
HERE=Path(__file__).resolve().parent


def engine(drill):
    sys.path.insert(0,str(drill))
    import prepare
    texts=[(HERE/'deep.cpp').read_bytes(),(HERE/'macro.cpp').read_bytes(),(drill/'restriction.cpp').read_bytes()]
    b=Path(tempfile.gettempdir())/('arbcube-deeper-'+hashlib.sha256(b''.join(texts)).hexdigest()[:12]+'.so')
    if not b.exists():
        subprocess.run(['c++','-O3','-std=c++17','-fPIC','-shared','-I',str(drill),str(HERE/'deep.cpp'),'-o',str(b)],check=True)
    lib=C.CDLL(str(b))
    lib.init_macro.argtypes=[prepare.INT,prepare.INT]
    lib.deep_x.argtypes=[prepare.KEY,prepare.UINT,C.c_int,C.c_int,np.ctypeslib.ndpointer(dtype=np.float32,flags='C_CONTIGUOUS')]
    lib.init_macro(*prepare.transitions(drill.parent))
    def f(b,g,level):
        v=np.empty((len(b),6,3,2),np.float32)
        lib.deep_x(b,g,len(b),level,v)
        return v
    return f


def main(drill,out):
    eng=engine(drill)
    out.mkdir(exist_ok=True,parents=True)
    results={}; pred={}
    for h in (4,5,6):
        sets={};timings={}
        for split in ('validation','test'):
            data=np.load(drill/'dataset'/(split+'.npz'))
            b=np.repeat(data['board'],4)
            g=np.tile(np.arange(4,dtype=np.uint8),len(b)//4)
            t=time.monotonic();v=eng(b,g,h);elapsed=time.monotonic()-t
            timings[split]=dict(seconds=elapsed,ms_per_case=elapsed*1000/len(b))
            sets[split]=(v,g,data['y'].reshape(-1,6))
        v,g,y=sets['validation']; grid=[]
        for w in (0,1,2):
            for be in (0,.05,.2,.5):
                q=-convert(v[:,:,w,0]+be*v[:,:,w,1],g)
                for t in (.5,1,2,4):
                    grid.append((metrics(q*t,y),[w,be,t]))
        val,choice=min(grid,key=lambda r:r[0]['ce']); w,be,t=choice
        v,g,y=sets['test']
        q=-convert(v[:,:,w,0]+be*v[:,:,w,1],g)*t
        pred[str(h)]=q
        results[str(h)]=dict(weight=(0,.25,.5)[w],beta=be,temp=t,validation=val,test=metrics(q,y),elapsed=timings,
            nodes=sum(6*3**i for i in range(h)))
        print(h,results[str(h)],flush=True)
        (out/'depth.json').write_text(json.dumps(results,indent=2))
        np.savez_compressed(out/'depth_predictions.npz',**pred)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--drill',type=Path,default=HERE.parent)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();main(a.drill,a.out)
