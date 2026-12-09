"""Cross-check downloads, GPU optimizer state, labels, held-out choices and local checkpoint inference."""
import argparse
from pathlib import Path
import json
import numpy as np

def main(root,scores,out,data,hard):
    allresults={}
    for group,job,arms in [('sweep','vertex',['mixed','macro','dual','mixed_second']),('curriculum','vertex_depth',['depth','depth_second']),('expanded','vertex_wide',['wide_large'])]:
        p=root/job;meta=json.loads((p/'job.json').read_text());assert meta['state']=='JOB_STATE_SUCCEEDED' and meta['machineSpec']['acceleratorType']=='NVIDIA_TESLA_T4'
        for arm in arms:
            loc=p/'result'/arm;rec={}
            for kind in (['graph','shared'] if arm.endswith('second') else ['graph','shared','rewired']):
                if arm.startswith('mixed'):
                    d=json.loads((loc/(kind+'.json')).read_text())
                    assert d['gradient_device']==d['optimizer_device']=='cuda:0'
                    expected=d['test_accuracy'];steps=d['steps']
                    pred=np.load(loc/(kind+'_scores.npy')).argmax(1)
                elif arm=='macro':
                    d=json.loads((loc/'results.json').read_text())[kind]
                    assert d['evidence']['gradient_device']==d['evidence']['moment_device']=='cuda:0'
                    expected=d['test']['accuracy'];steps=d['steps'];pred=np.load(loc/'predictions.npz')[kind].argmax(1)
                elif arm=='dual':
                    d=json.loads((loc/'metrics.json').read_text())[kind]
                    assert d['gradient']['gradient']==d['gradient']['adam']=='cuda:0'
                    expected=d['test_acc'];steps=d['steps'];pred=np.load(loc/'predictions.npz')[kind]
                else:
                    d=json.loads((loc/(kind+'.json')).read_text())
                    assert d['optimizer_evidence']['gradient']==d['optimizer_evidence']['adam']=='cuda:0'
                    expected=d['near_test']['acc'];steps=d['steps'];pred=np.load(loc/(kind+'_near.npy')).argmax(1)
                y=np.load(data/'test.npz')['y'].reshape(-1,6)
                correct=y[np.arange(len(y)),pred];assert np.isclose(correct.mean(),expected)
                def compare(panel,gpu):
                    ss=np.load(scores/(arm+'_'+kind+'__'+panel+'.npy'));ix=np.arange(len(ss))
                    diff=ss.max(1)-ss[ix,gpu]
                    # Ties across GPU and CPU reductions are allowed only within a small logit gap.
                    assert float(max(diff))<.005,(arm,kind,max(diff))
                    return {'argmax_mismatches':int((ss.argmax(1)!=gpu).sum()),'max_logit_regret':float(max(diff))}
                row={'optimizer_steps':steps,'test_correct_gpu':int(correct.sum()),'cpu_replay':compare('test',pred)}
                if arm.startswith('depth') or arm=='wide_large':
                    cp=np.load(loc/(kind+'_far.npy')).argmax(1);hy=np.load(hard)['y'].reshape(-1,6)
                    assert np.isclose(hy[np.arange(len(hy)),cp].mean(),d['far_test']['acc'])
                    row['cpu_hard_replay']=compare('hard_panel',cp)
                rec[kind]=row
            allresults[arm]=rec
    out.write_text(json.dumps(allresults,indent=2)+'\n')
    print('Verified',sum(len(v) for v in allresults.values()),'CUDA-trained checkpoints;',sum(m['optimizer_steps'] for v in allresults.values() for m in v.values()),'optimizer updates.')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ['root','scores','out','data','hard']:p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();main(a.root,a.scores,a.out,a.data,a.hard)
