"""Audit the released broad training ranges using the individual paired boards."""
import json,sys
from pathlib import Path
import numpy as np
from paired import stats
from classical import metrics

def main(folder,drill,parent,out):
    configurations={
        'validation':drill/'dataset/validation.npz','test':drill/'dataset/test.npz',
        'hard_val':parent/'hard_val.npz','hard_panel':parent/'hard_panel.npz','confirmation':parent/'confirmation.npz'}
    result={}
    for split,z in configurations.items():
        y=np.load(z)['y']
        qs={}
        for k in ('broad_typed','broad_shared','broad_rewired','broad_boost','typed_typed','typed_shared','typed_rewired','typed_boost','typed_classical'):
            f=folder/(k+'__'+split+'.npy')
            if f.is_file():qs[k]=np.load(f)
        if 'broad_typed' not in qs:continue
        qs['graph']=qs['broad_typed']
        row=stats(y,qs)
        for k,q in qs.items():row[k]['ce']=metrics(q,y.reshape(-1,6))['ce']
        result[split]=row
    out.write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    for k in ('folder','drill','parent','out'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();main(a.folder,a.drill,a.parent,a.out)
