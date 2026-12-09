import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from train import read,batch_loss,summarize,sample
from history_policy import HistoryPolicy
BASE=Path(__file__).resolve().parent
def histories(ds):
    a=ds['move'].numpy();sid=ds['solve_id'].numpy()
    p=np.full(len(a),27,dtype='int64');q=p.copy()
    ix=np.flatnonzero(sid[1:]==sid[:-1])+1;p[ix]=a[ix-1];q[ix]=p[ix-1]
    return torch.from_numpy(np.stack([q,p],axis=-1))
def prior(ds,h,ids):
    h=h.numpy()[ids];a=ds['move'].numpy()[ids]
    U=np.bincount(a,minlength=27)+1;U=U/U.sum()
    B=np.zeros((28,27));np.add.at(B,(h[:,1],a),1);B=(B+12*U)/(B.sum(1,keepdims=True)+12)
    T=np.zeros((28,28,27));np.add.at(T,(h[:,0],h[:,1],a),1);T=(T+30*B[None,:,:])/(T.sum(2,keepdims=True)+30)
    return torch.tensor(np.log(T),dtype=torch.float32)
@torch.inference_mode()
def predict(m,d,h,ids):
    m.eval();a=[];s=[];c=[]
    for i in torch.as_tensor(ids).split(256):
        aa,ss,cc=m(d['state'][i],h[i]);a.append(aa.log_softmax(1));s.append(ss.log_softmax(1));c.append(cc)
    return torch.cat(a),torch.cat(s),torch.cat(c)
def train(args):
    torch.manual_seed(737);torch.set_num_threads(args.threads)
    d=read(args.data/'human_states.npz');h=histories(d);split=d['split'].numpy();sid=d['solve_id'].numpy()
    tr=np.flatnonzero(split==0);val=sample(np.flatnonzero(split==1),8192,np.random.default_rng(107));te=np.flatnonzero(split==2)
    real=np.unique(sid[tr]); real=np.random.default_rng(888).permutation(real)
    real=real[:max(1,round(args.fraction*len(real)))]
    tr=tr[np.isin(sid[tr],real)]
    model=HistoryPolicy(use_edges=not args.self_only);model.prior.copy_(prior(d,h,tr))
    opt=torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.001)
    result={'config':model.config,'seed':737,'distinct_training_solves':len(real),'distinct_eligible_moves':len(tr),'fraction':args.fraction,
            'n_parameters':sum(p.numel() for p in model.parameters()),'selected_by':'validation next-move NLL','epochs':[]}
    start=time.monotonic();seen=set();best=float('inf')
    # Constrain presentations to a common budget. With a full corpus, visit every transition
    # once before resampling. Smaller fractions cycle through their permitted solves.
    rng=np.random.default_rng(351); buf=np.array([],dtype=int)
    for e in range(args.epochs):
        while len(buf)<args.epoch_examples:buf=np.concatenate((buf,rng.permutation(tr)))
        ix=buf[:args.epoch_examples];buf=buf[args.epoch_examples:];seen.update(ix)
        model.train()
        for i in torch.from_numpy(ix).split(192):
            opt.zero_grad(set_to_none=True)
            loss=batch_loss(model(d['state'][i],h[i]),d['move'][i].long(),d['stage'][i].long(),d['remaining'][i].float())
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3);opt.step()
        metrics=summarize(predict(model,d,h,val),d,val,False)
        result['epochs'].append(metrics)
        if metrics['move_nll']<best:
            best=metrics['move_nll'];result['selected_epoch']=e+1
            path=args.out/'checkpoints'/(args.name+'.pt');tmp=path.with_suffix('.tmp')
            torch.save({'config':model.config,'state_dict':model.state_dict()},tmp);tmp.replace(path)
        print(args.name,'epoch',e+1,'val',metrics['top1'],metrics['move_nll'],round(time.monotonic()-start,1),flush=True)
    model.load_state_dict(torch.load(args.out/'checkpoints'/(args.name+'.pt'),weights_only=True)['state_dict'])
    result.update(human_presentations=args.epochs*args.epoch_examples,unique_training_rows_seen=len(seen),
                  runtime_seconds=time.monotonic()-start,val_best=best)
    preds=predict(model,d,h,te);result['test']=summarize(preds,d,te)
    # Paired sufficient statistics per held-out solve allow athlete-clustered confidence intervals.
    y=d['move'][te];correct=(preds[0].argmax(1)==y).numpy()
    ngram=model.prior[h[te,0],h[te,1]].argmax(1)
    ngram_correct=(ngram==y).numpy()
    result['paired_by_solve']={str(int(k)):[int((sid[te]==k).sum()),int(correct[sid[te]==k].sum()),int(ngram_correct[sid[te]==k].sum())] for k in np.unique(sid[te])}
    (args.out/(args.name+'.json')).write_text(json.dumps(result,indent=2))
    print(args.name,'heldout', {k:v for k,v in result['test'].items() if k!='subgroups'},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--self-only',action='store_true');p.add_argument('--fraction',type=float,default=1.)
    p.add_argument('--epoch-examples',type=int,default=110592);p.add_argument('--epochs',type=int,default=3);p.add_argument('--threads',type=int,default=2)
    p.add_argument('--name',default='history_graph');p.add_argument('--out',type=Path,default=BASE);p.add_argument('--data',type=Path,default=BASE.parent/'data')
    train(p.parse_args())
