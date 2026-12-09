"""Train and evaluate the supervised human-style policy on whole-athlete splits."""
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from policy import Policy, STAGES, symmetries
HERE=Path(__file__).resolve().parent
TRANSFORM=symmetries()
def read(path):
    with np.load(path,allow_pickle=False) as f:
        ds={k:torch.from_numpy(f[k].copy()) for k in ('state','move','stage','remaining','solve_id','split','sub8') if k in f}
    assert ds['state'].ndim==2 and ds['state'].shape[1]==54
    assert ds['state'].amax()<=5 and ds['move'].amax()<27 and ds['stage'].amax()<7
    return ds
def symmetry(x,y,idx):
    gather,colors,labels=TRANSFORM
    x=x.gather(1,gather[idx])
    x=colors[idx].gather(1,x.long())
    return x,labels[idx].gather(1,y[:,None]).squeeze(1)
def sample(ix,n,rng):
    ix=np.asarray(ix)
    return rng.choice(ix,size=min(len(ix),n),replace=False)
def batch_loss(out,y,s,d):
    m,p,c=out
    return F.cross_entropy(m,y)+.5*F.cross_entropy(p,s)+.5*F.mse_loss(c/30.,d/30.)
def fit_epoch(model,opt,data,ix,augment,seed,batch):
    model.train()
    gen=torch.Generator().manual_seed(seed)
    for ids in torch.as_tensor(ix).split(batch):
        x=data['state'][ids]; y=data['move'][ids].long()
        if augment:x,y=symmetry(x,y,torch.randint(48,(len(ids),),generator=gen))
        opt.zero_grad(set_to_none=True)
        loss=batch_loss(model(x),y,data['stage'][ids].long(),data['remaining'][ids].float())
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3);opt.step()
@torch.inference_mode()
def pred(model,data,ix,symavg=False,batch=256):
    model.eval();all_m=[];all_s=[];all_d=[]
    for ids in torch.as_tensor(ix).split(batch):
        x=data['state'][ids]
        if symavg:
            px=torch.zeros(len(ids),27);ps=torch.zeros(len(ids),7);cost=torch.zeros(len(ids))
            for i in range(48):
                group=torch.full((len(ids),),i,dtype=torch.long)
                xx,_=symmetry(x,torch.zeros(len(x),dtype=torch.long),group)
                m,s,d=model(xx)
                px+=m.softmax(1)[:,TRANSFORM[2][i]]
                ps+=s.softmax(1);cost+=d
            all_m.append((px/48).clamp(min=1e-9).log())
            all_s.append((ps/48).clamp(min=1e-9).log());all_d.append(cost/48)
        else:
            m,s,d=model(x)
            all_m.append(m.log_softmax(1));all_s.append(s.log_softmax(1));all_d.append(d)
    return torch.cat(all_m),torch.cat(all_s),torch.cat(all_d)
def summarize(preds,data,ix,subsets=True):
    m,s,d=preds;yt=data['move'][ix].long();st=data['stage'][ix].long();rem=data['remaining'][ix].float()
    def measures(mask):
        if not int(mask.sum()):return dict(n=0)
        return dict(n=int(mask.sum()),top1=float((m[mask].argmax(1)==yt[mask]).float().mean()),
            top3=float((m[mask].topk(3).indices==yt[mask,None]).any(1).float().mean()),
            stage_accuracy=float((s[mask].argmax(1)==st[mask]).float().mean()),
            remaining_mae=float((d[mask]-rem[mask]).abs().mean()),
            move_nll=float(F.nll_loss(m[mask],yt[mask])))
    out=measures(torch.ones(len(ix),dtype=torch.bool))
    if subsets:
        groups={k:st==i for i,k in enumerate(STAGES)}
        groups.update({'all F2L':(st>=1)&(st<=4),'last layer':st>=5,'rotation actions':yt>=18,'face-turn actions':yt<18})
        if 'sub8' in data:
            sk=data['sub8'][ix];groups.update({'sub-8':sk==1,'8-plus':sk==0,'unknown skill':sk<0})
        out['subgroups']={k:measures(v) for k,v in groups.items()}
    return out
def run(args):
    torch.manual_seed(args.seed);torch.set_num_threads(args.threads)
    data=read(args.data/'human_states.npz');pre=read(args.data/'synthetic_states.npz') if args.pre else None
    parts={s:np.flatnonzero(data['split'].numpy()==v) for s,v in [('train',0),('val',1),('test',2)]}
    for p in parts:
        if not len(parts[p]):raise ValueError('Empty '+p)
    val=sample(parts['val'],8192,np.random.default_rng(107))
    test=parts['test']
    model=Policy(args.kind,args.width,args.drop_cubie)
    out=args.output;out.mkdir(exist_ok=True,parents=True)
    ckpt=out/'checkpoints';ckpt.mkdir(exist_ok=True)
    result={'model':args.name,'config':model.config,'params':sum(p.numel() for p in model.parameters()),
        'seed':args.seed,'augment':args.augment,'pretrain':bool(pre),'split_sizes':{k:len(v) for k,v in parts.items()},
        'epochs':[],'selected_by':'lowest held-out validation move negative log likelihood'}
    start=time.monotonic()
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    if pre:
        pool=np.flatnonzero(pre['split'].numpy()==0) if 'split' in pre else np.arange(len(pre['move']))
        ids=sample(pool,args.pre_examples,np.random.default_rng(411))
        fit_epoch(model,opt,pre,ids,args.augment,171,args.batch)
        result['synthetic_presentations']=len(ids)
    opt=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    seen=np.zeros(len(data['move']),bool)
    best=float('inf')
    for epoch in range(args.epochs):
        ids=sample(parts['train'],args.epoch_examples,np.random.default_rng(454+epoch))
        seen[ids]=True
        fit_epoch(model,opt,data,ids,args.augment,238+epoch,args.batch)
        valmetrics=summarize(pred(model,data,val),data,val,False)
        result['epochs'].append(valmetrics|{'train_presentations':len(ids)})
        if valmetrics['move_nll']<best:
            best=valmetrics['move_nll'];result['selected_epoch']=epoch+1
            file=ckpt/(args.name+'.pt');temp=file.with_suffix('.tmp')
            torch.save({'config':model.config,'state_dict':model.state_dict()},temp);temp.replace(file)
        print(args.name,'epoch',epoch+1,'val NLL',round(valmetrics['move_nll'],4),'secs',round(time.monotonic()-start,1),flush=True)
    model.load_state_dict(torch.load(ckpt/(args.name+'.pt'),weights_only=True)['state_dict'])
    result['distinct_training_states_sampled']=int(seen.sum())
    result['distinct_training_solves_sampled']=len(torch.unique(data['solve_id'][torch.from_numpy(seen)]))
    result['train_seconds']=time.monotonic()-start
    result['test']=summarize(pred(model,data,test),data,test)
    if args.ensemble:
        ix=sample(test,2048,np.random.default_rng(733))
        result['single_same_subset']=summarize(pred(model,data,ix),data,ix,False)
        result['symmetry_average']=summarize(pred(model,data,ix,True),data,ix,False)
    result['total_seconds']=time.monotonic()-start
    (out/(args.name+'.json')).write_text(json.dumps(result,indent=2))
    print(args.name,'held-out', {k:v for k,v in result['test'].items() if k!='subgroups'},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=HERE.parent/'data')
    p.add_argument('--output',type=Path,default=HERE)
    p.add_argument('--kind',choices=['rgcn','gine','gatv2','mlp','transformer'],default='rgcn')
    p.add_argument('--name',default='rgcn');p.add_argument('--seed',type=int,default=224)
    p.add_argument('--width',type=int,default=24);p.add_argument('--threads',type=int,default=3)
    p.add_argument('--batch',type=int,default=128);p.add_argument('--epochs',type=int,default=3)
    p.add_argument('--epoch-examples',type=int,default=110592);p.add_argument('--pre-examples',type=int,default=32768)
    p.add_argument('--drop-cubie',action='store_true');p.add_argument('--no-augment',dest='augment',action='store_false')
    p.add_argument('--no-pretrain',dest='pre',action='store_false');p.add_argument('--ensemble',action='store_true')
    run(p.parse_args())
