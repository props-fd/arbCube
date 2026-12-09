"""Fit and evaluate the temporal extension; run from any directory with --root and --output."""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from context_policy import (WIDTH, PAD, MoveCounts, TemporalModel, ContextPolicy,
                            component_scores, normalized)

SEED = 20261209


def histories(move,solve):
    """Only past actions within the same contiguous solve enter input history."""
    starts = np.r_[True,solve[1:]!=solve[:-1]]
    assert len(np.unique(solve)) == starts.sum()
    pos = np.arange(len(solve)) - np.maximum.accumulate(np.where(starts,np.arange(len(solve)),0))
    result = np.full((len(solve),WIDTH),PAD,dtype=np.int64)
    for shift in range(1,WIDTH+1):
        target = np.flatnonzero(pos>=shift)
        result[target,-shift] = move[target-shift]
    assert (result[pos==0]==PAD).all()
    return result,pos


def evaluate_model(net,h):
    net.eval()
    with torch.inference_mode():
        g,c = zip(*(net(x) for x in torch.as_tensor(h).split(512)))
    return torch.cat(g).log_softmax(1),torch.cat(c).log_softmax(2)


def train_temporal(h,y,stage,train,valid,output):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = TemporalModel()
    opt = torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.02)
    curves = []
    best = float('inf')
    for epoch in range(1,19):
        net.train()
        for idx in np.array_split(rng.permutation(train),int(np.ceil(len(train)/512))):
            general, conditional = net(torch.from_numpy(h[idx]))
            truth,phase = torch.as_tensor(y[idx]),torch.as_tensor(stage[idx])
            selected = conditional[torch.arange(len(idx)),phase]
            loss = F.cross_entropy(general,truth) + F.cross_entropy(selected,truth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),3)
            opt.step()
        g,c = evaluate_model(net,h[valid])
        k = torch.arange(len(valid))
        # Phase labels are available on validation for choosing the temporal-only model.
        nll = float(-(g[k,y[valid]]+c[k,stage[valid],y[valid]]).mean()/2)
        curves.append(nll)
        if nll < best:
            torch.save(net.state_dict(),output/'temporal.pt')
            best,selected_epoch = nll,epoch
        if epoch in [10,15]:
            for group in opt.param_groups:
                group['lr'] *= .4
        print('temporal',epoch,'validation loss',round(nll,5),flush=True)
    net.load_state_dict(torch.load(output/'temporal.pt',weights_only=True))
    return net, {'validation_loss_by_epoch':curves,'selected_epoch':selected_epoch,
                 'train_presentations':len(train)*len(curves),'parameters':sum(x.numel() for x in net.parameters())}


def fit_weights(x,y,counts_only=False):
    """Small convex log-linear calibration on an athlete-disjoint validation sample."""
    if counts_only:
        x = x[:,:,:2]
    w = torch.tensor([1.,.4,.2,.1][:x.shape[-1]],requires_grad=True)
    opt = torch.optim.LBFGS([w],max_iter=80,line_search_fn='strong_wolfe',tolerance_grad=1e-7)
    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(x@w,y)
        loss.backward()
        return loss
    opt.step(closure)
    out = w.detach()
    return torch.cat((out,torch.zeros(4-len(out))))


def batched_base(policy,states,h):
    with torch.inference_mode():
        pairs = [policy.base(states[i:i+512],h[i:i+512]) for i in range(0,len(h),512)]
    m,s = zip(*pairs)
    return torch.cat(m),torch.cat(s)


def metrics(logp,y,mask):
    preds = logp[mask]; truth = y[mask]
    return {'n':int(len(truth)),'top1':float((preds.argmax(1)==truth).mean()),
            'top3':float((np.argpartition(preds,-3,axis=1)[:,-3:]==truth[:,None]).any(axis=1).mean()),
            'nll':float(-preds[np.arange(len(truth)),truth].mean())}


def main(args):
    start = time.monotonic()
    root,output = args.root.resolve(),args.output.resolve()
    output.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(args.threads)
    with np.load(root/'data/human_states.npz') as raw:
        state = raw['state']; y = raw['move'].astype('int64'); stage = raw['stage'].astype('int64')
        solve = raw['solve_id']; split = raw['split']
    h,pos = histories(y,solve)
    train,val,test = (np.flatnonzero(split==i) for i in (0,1,2))
    # Validation row selection is deterministic and independent of the labels.
    val = np.sort(np.random.default_rng(107).choice(val,size=16384,replace=False))
    net,curve = train_temporal(h,y,stage,train,val,output)
    counts = MoveCounts().fit(h[train],y[train])
    counts.save(output/'counts.npz')
    configs = {}
    for a in (2,6,15,40):
        p = counts.predict(h[val],a)[0]
        configs[a] = float(-p[np.arange(len(val)),y[val]].mean())
    strength = min(configs,key=configs.get)
    settings = {'width':WIDTH,'ngram_strength':strength,'weights':{}}
    parts = {}; logps = {}
    for cohort,ix in [('validation',val),('test',test)]:
        g,c = evaluate_model(net,h[ix])
        long,short = map(torch.from_numpy,counts.predict(h[ix],strength))
        parts[cohort] = (g,c,long,short)
        if cohort=='test':
            logps['ngram'] = long.numpy()
            logps['temporal'] = g.numpy()
    for basearm,arm in [('original','physical'),('original_rewired','rewired'),('tree','tree_context')]:
        print('scoring',basearm,flush=True)
        policy = ContextPolicy(root,output,basearm)
        for cohort,ix in [('validation',val),('test',test)]:
            m,s = batched_base(policy,state[ix],h[ix])
            g,c,long,short = parts[cohort]
            x = component_scores(m,s,(g,c),(long,short))
            fit_arms = [arm,'tree_counts'] if arm=='tree_context' else [arm]
            for name in fit_arms:
                if cohort=='validation':
                    w = fit_weights(x,torch.from_numpy(y[ix]),name=='tree_counts')
                    settings['weights'][name] = w.tolist()
                else:
                    w = torch.tensor(settings['weights'][name])
                    logps[name] = normalized(x @ w).numpy()
            if cohort=='test':
                logps[basearm] = m.numpy()
        policy.close()
    (output/'settings.json').write_text(json.dumps(settings,indent=2)+'\n')
    probes = np.random.default_rng(SEED).choice(len(test),150,replace=False)
    max_diff = {}
    for arm in logps:
        policy = ContextPolicy(root,output,arm)
        got = policy.predict(state[test[probes]],h[test[probes]])
        max_diff[arm] = float(np.max(np.abs(got-logps[arm][probes])))
        assert np.allclose(got,logps[arm][probes],atol=1e-4)
        assert np.allclose(np.exp(got).sum(1),1.,atol=1e-5)
        policy.close()
    ty,ts,tp = y[test],stage[test],pos[test]
    with gzip.open(root/'data/human_trajectories.jsonl.gz','rt') as fh:
        people = {r['row_id']:r['athlete'] for r in map(json.loads,fh)}
    people,ai = np.unique([people[k] for k in solve[test]],return_inverse=True)
    weights = np.random.default_rng(288).multinomial(len(people),np.full(len(people),1/len(people)),size=8000)
    masks = {'all':np.ones(len(ty),dtype=bool),'cross':ts==0,'pairs':(ts>=1)&(ts<=4),'last_layer':ts>=5,
             'first':tp==0,'moves2to3':(tp>=1)&(tp<=2),'moves4to10':(tp>=3)&(tp<10),'moves11plus':tp>=10}
    for si,name in enumerate(['cross','pair1','pair2','pair3','pair4','orientation','permutation']):
        masks[name] = ts==si
    per = {}
    for name,mask in masks.items():
        group = per[name] = {'metrics':{arm:metrics(p,ty,mask) for arm,p in logps.items()},
                              'physical_minus_comparator_top1':{}}
        corr = logps['physical'][mask].argmax(1)==ty[mask]
        denom = weights @ np.bincount(ai[mask],minlength=len(people))
        for arm,p in logps.items():
            if arm=='physical':continue
            delta = corr.astype(float) - (p[mask].argmax(1)==ty[mask])
            totals = weights @ np.bincount(ai[mask],weights=delta,minlength=len(people))
            interval = np.quantile(totals[denom>0]/denom[denom>0],[.025,.975])
            group['physical_minus_comparator_top1'][arm] = [float(delta.mean()),*map(float,interval)]
    full = {'counts':{'training_actions':len(train),'training_solves':len(np.unique(solve[train])),
                      'validation_sample_actions':len(val),'test_actions':len(test),'test_solves':len(np.unique(solve[test])),
                      'test_athletes':len(people)},'seed':SEED,'training':curve,
            'ngram_validation_nll':configs,'settings':settings,'held_out':per,'max_inference_abs_diff':max_diff,
            'runtime_seconds':time.monotonic()-start}
    (output/'metrics.json').write_text(json.dumps(full,indent=2)+'\n')
    print(json.dumps(per['all'],indent=2),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--threads',type=int,default=2)
    main(p.parse_args())
