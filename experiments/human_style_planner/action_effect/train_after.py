"""Fit the action-conditioned ranker and evaluate a validation-calibrated residual on matched base policies."""
import argparse
import gzip
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from afterstate import Geometry,Ranker,AfterstatePolicy

SEED = 32791


def cached_features(geometry,states,indices,path):
    ids = np.asarray(indices)
    f = np.lib.format.open_memmap(path,mode='w+',dtype='int8',shape=(len(ids),28,42))
    for start in range(0,len(ids),768):
        i = ids[start:start+768]
        f[start:start+len(i)] = geometry.features(states[i])
    f.flush()
    return f


@torch.inference_mode()
def score(net,features,history,centers):
    net.eval()
    return torch.cat([net(torch.as_tensor(features[i:i+384]),torch.as_tensor(history[i:i+384,-4:]),
                          torch.as_tensor(centers[i:i+384])).log_softmax(1) for i in range(0,len(history),384)])


def train_model(features,h,centers,y,n,output):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = Ranker()
    opt = torch.optim.AdamW(net.parameters(),lr=.0025,weight_decay=.012)
    best_epoch,best = 0,float('inf')
    curve = []
    for epoch in range(1,17):
        net.train()
        for ids in np.array_split(rng.permutation(n),int(np.ceil(n/512))):
            logits = net(torch.from_numpy(features[ids]),torch.from_numpy(h[ids,-4:]),
                         torch.from_numpy(centers[ids]))
            loss = F.cross_entropy(logits,torch.from_numpy(y[ids]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
            opt.step()
        p = score(net,features[n:],h[n:],centers[n:])
        nll = float(F.nll_loss(p,torch.from_numpy(y[n:])))
        curve.append(nll)
        if nll < best:
            best,best_epoch = nll,epoch
            torch.save(net.state_dict(),output/'ranker.pt')
        if epoch in (9,13):
            for group in opt.param_groups: group['lr'] *= .45
        print('epoch',epoch,'val',round(nll,5),flush=True)
    net.load_state_dict(torch.load(output/'ranker.pt',weights_only=True))
    return net,{'validation_curve':curve,'epoch':best_epoch,'parameters':sum(p.numel() for p in net.parameters()),
                'presentations':n*len(curve)}


def calibrate(base,residual,y):
    w = torch.tensor([1.,.1],requires_grad=True)
    opt = torch.optim.LBFGS([w],max_iter=64,line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad(); loss = F.cross_entropy(base*w[0]+residual*w[1],y); loss.backward()
        return loss
    opt.step(closure)
    trial = w.detach()
    accepted = float(F.cross_entropy(base*trial[0]+residual*trial[1],y)) < float(F.cross_entropy(base,y))
    return trial if accepted else torch.tensor([1.,0.])


def main(args):
    start = time.monotonic()
    root,cx,cr,out = (p.resolve() for p in (args.root,args.context_directory,args.context_results,args.output))
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    sys.path.insert(0,str(cx))
    from context_policy import ContextPolicy
    from run import histories,metrics
    with np.load(root/'data/human_states.npz') as ds:
        s = ds['state']; y = ds['move'].astype(np.int64); ids = ds['solve_id']
        stage,split = ds['stage'],ds['split']
    h,position = histories(y,ids)
    tr = np.flatnonzero(split==0)
    # Same preexisting deterministic calibration cohort, disjoint from trained athlete IDs.
    val = np.sort(np.random.default_rng(107).choice(np.flatnonzero(split==1),16384,replace=False))
    te = np.flatnonzero(split==2)
    geometry = Geometry(root)
    for mv in range(27):
        inv = (mv//3)*3 + 2-(mv%3)
        assert np.array_equal(geometry.perms[mv+1][geometry.perms[inv+1]],np.arange(54))
    # Stored action must reproduce its successor coordinates wherever a next row exists.
    in_solve = np.flatnonzero(ids[1:]==ids[:-1])[::97]
    assert np.array_equal(np.take_along_axis(s[in_solve],geometry.perms[1+y[in_solve]],axis=1),s[in_solve+1])
    train_val = np.r_[tr,val]
    print('building candidate effects',flush=True)
    with tempfile.TemporaryDirectory() as temp:
        f = cached_features(geometry,s,train_val,Path(temp)/'features.npy')
        net,curve = train_model(f,h[train_val],s[train_val,4::9],y[train_val],len(tr),out)
        va = score(net,f[len(tr):],h[val],s[val,4::9])
    # The ranker alone sees no actual future and scores the same 27 moves at inference.
    pred = []
    for start_ix in range(0,len(te),384):
        ix = te[start_ix:start_ix+384]
        pred.append(score(net,geometry.features(s[ix]),h[ix],s[ix,4::9]))
    tt = torch.cat(pred)
    short = np.load(root/'model/checkpoints/boosted_prior.npy')
    vr = va - torch.from_numpy(short[h[val,-2],h[val,-1]])
    rr = tt - torch.from_numpy(short[h[te,-2],h[te,-1]])
    results = {'ranker_alone':tt.numpy()}
    settings = {'coefs':{}}
    for arm in ('physical','rewired','tree_context','tree_counts'):
        print('calibrate',arm,flush=True)
        base = ContextPolicy(root,cr,arm)
        bv = torch.from_numpy(base.predict(s[val],h[val]))
        w = calibrate(bv,vr,torch.from_numpy(y[val]))
        settings['coefs'][arm] = w.tolist()
        bt = torch.from_numpy(base.predict(s[te],h[te]))
        results['before_'+arm] = bt.numpy()
        results[arm] = (bt*w[0]+rr*w[1]).log_softmax(1).numpy()
        base.close()
    (out/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    p = AfterstatePolicy(root,cx,cr,out,'physical')
    probes = np.arange(0,len(te),477)
    np.testing.assert_allclose(p.predict(s[te[probes]],h[te[probes]]),results['physical'][probes],atol=2e-4)
    p.close()
    ty,ts = y[te],stage[te]
    with gzip.open(root/'data/human_trajectories.jsonl.gz','rt') as f:
        athletes = {x['row_id']:x['athlete'] for x in map(json.loads,f)}
    names,ai = np.unique([athletes[i] for i in ids[te]],return_inverse=True)
    weights = np.random.default_rng(288).multinomial(len(names),np.full(len(names),1/len(names)),size=8000)
    groups = {}
    for k,mask in {'all':np.ones(len(te),dtype=bool),'cross':ts==0,'pairs':(ts>=1)&(ts<=4),
                   'last_layer':ts>=5,'first':position[te]==0}.items():
        d = groups[k] = {'metrics':{a:metrics(l,ty,mask) for a,l in results.items()},'physical_minus':{}}
        a = results['physical'][mask].argmax(1)==ty[mask]
        denom = weights@np.bincount(ai[mask],minlength=len(names))
        for arm,log in results.items():
            delta = a.astype(float) - (log[mask].argmax(1)==ty[mask])
            diff = weights@np.bincount(ai[mask],delta,minlength=len(names))
            d['physical_minus'][arm] = [float(delta.mean()),*map(float,np.quantile(diff/denom,[.025,.975]))]
    report = {'rows':[len(tr),len(val),len(te)],'athletes':len(names),'held_out':groups,'coefs':settings,
              'ranker_fit':curve,'inverse_permutations_checked':27,'observed_transitions_checked':len(in_solve),
              'inference_probe_n':len(probes),'seed':SEED,'runtime_seconds':time.monotonic()-start}
    (out/'metrics.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(groups['all'],indent=2),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['root','context-directory','context-results','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--threads',type=int,default=2)
    main(p.parse_args())
