"""Compare the fitted physical action-effect policy versus frozen and matched arms on direct turns."""
import argparse
import gzip
import json
import sys
from pathlib import Path
import numpy as np
import torch
from afterstate import AfterstatePolicy


def main(args):
    sys.path.insert(0,str(args.context_directory.resolve()))
    sys.path.insert(0,str(args.root.resolve()/'model'))
    from context_policy import ContextPolicy
    from cubie_audit import rotation_keys
    from run import histories
    torch.set_num_threads(args.threads)
    with np.load(args.root/'data/human_states.npz') as ds:
        state = ds['state']; y = ds['move']; sid = ds['solve_id']; split = ds['split']
        origins = ds['action_origin']
    h,pos = histories(y,sid)
    tr,te = (np.flatnonzero(split==i) for i in (0,2))
    keys = rotation_keys(state[np.r_[tr,te]])
    known = set(keys[:len(tr)])
    novel = np.fromiter((k not in known for k in keys[len(tr):]),bool,len(te))
    direct = origins[te]==0
    clean = pos[te]>=10
    for shift in range(1,11):
        eligible = te>=shift
        clean[eligible] &= origins[te[eligible]-shift]<=1
    groups = {'direct':direct,'novel_direct':novel & direct,'novel_direct_clean10':novel & direct & clean}
    with gzip.open(args.root/'data/human_trajectories.jsonl.gz','rt') as f:
        people = {v['row_id']:v['athlete'] for v in map(json.loads,f)}
    names,aid = np.unique([people[s] for s in sid[te]],return_inverse=True)
    boot = np.random.default_rng(288).multinomial(len(names),np.full(len(names),1/len(names)),size=8000)
    out = {group:{'n':int(mask.sum()),'metrics':{}} for group,mask in groups.items()}
    for arm in ('physical','before_physical','rewired','tree_context','original'):
        if arm in ('before_physical','original'):
            p = ContextPolicy(args.root,args.context_results,'physical' if arm=='before_physical' else 'original')
        else:
            p = AfterstatePolicy(args.root,args.context_directory,args.context_results,args.output,arm)
        logp = p.predict(state[te],h[te])
        p.close()
        correct = (logp.argmax(1)==y[te]).astype(float)
        if arm=='physical':target = correct
        for k,m in groups.items():
            total = boot@np.bincount(aid[m],minlength=len(names))
            d = target[m]-correct[m]
            changes = boot@np.bincount(aid[m],d,minlength=len(names))
            overlap = total>0
            ci = np.quantile(changes[overlap]/total[overlap],[.025,.975])
            out[k]['metrics'][arm] = {'top1':float(correct[m].mean()),
                                      'nll':float(-logp[np.flatnonzero(m),y[te][m]].mean()),
                                      'physical_minus_arm':[float(d.mean()),*map(float,ci)]}
    (args.output/'slices.json').write_text(json.dumps(out,indent=2)+'\n')
    print(json.dumps(out['novel_direct'],indent=2),flush=True)


if __name__=='__main__':
    a = argparse.ArgumentParser(description=__doc__)
    for name in ['root','context-directory','context-results','output']:
        a.add_argument('--'+name,type=Path,required=True)
    a.add_argument('--threads',type=int,default=2)
    main(a.parse_args())
