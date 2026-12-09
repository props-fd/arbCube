import argparse
import json
from pathlib import Path
from time import monotonic
import numpy as np
import torch
from dual_model import DualRank

HERE=Path(__file__).resolve().parent

def run(out,device,epochs,models,seed):
    out.mkdir(parents=True,exist_ok=True)
    device=torch.device(device)
    torch.set_num_threads(2)
    splits={}
    for split in ['train','validation','test']:
        z=np.load(HERE/'data'/f'{split}.npz')
        splits[split]=(torch.as_tensor(z['x'],device=device),torch.as_tensor(z['y'],device=device).float())
    train,validation,test=[splits[s] for s in ['train','validation','test']]
    hw=torch.cuda.get_device_name(0) if device.type=='cuda' else str(device)
    print('TRAINING_DEVICE',hw,device,torch.__version__,flush=True)
    summary={};pred={}
    for kind in models:
        w=112 if kind=='shared' else 24
        torch.manual_seed(seed)
        rng=np.random.default_rng(seed)
        net=DualRank(kind,w).to(device)
        opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.001)
        sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs,eta_min=.00025)
        logs=[];best=1e9;steps=0;start=monotonic()
        def evaluate(data):
            x,y=data
            with torch.inference_mode():
                scores=torch.cat([net(k) for k in x.split(256)])
                loss=-(scores.log_softmax(-1)*y).sum(-1)/y.sum(-1)
                chosen=scores.argmax(-1)
                hits=y.gather(1,chosen[:,None]).mean()
            return float(loss.mean()),float(hits),chosen.cpu().numpy()
        for epoch in range(epochs):
            net.train()
            for ix in np.array_split(rng.permutation(len(train[0])),(len(train[0])+255)//256):
                opt.zero_grad(set_to_none=True)
                scores=net(train[0][ix]);target=train[1][ix]
                loss=(-(scores.log_softmax(-1)*target).sum(-1)/target.sum(-1)).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(),3)
                opt.step();steps+=1
                if steps==1:
                    param=next(p for p in net.parameters() if p.grad is not None)
                    evidence={'gradient':str(param.grad.device),'adam':str(opt.state[param]['exp_avg'].device),'norm':float(param.grad.norm())}
                    print('GRADIENT',kind,evidence,flush=True)
            sched.step();net.eval()
            ce,acc,_=evaluate(validation);logs.append([ce,acc])
            print('EPOCH',kind,epoch+1,ce,acc,flush=True)
            if ce<best:
                best=ce
                torch.save({'kind':kind,'width':w,'state':{k:v.detach().cpu() for k,v in net.state_dict().items()}},out/f'{kind}.pt')
        net.load_state_dict(torch.load(out/f'{kind}.pt',map_location=device,weights_only=True)['state'])
        net.eval()
        ce,acc,choice=evaluate(test)
        vce,vacc,vchoice=evaluate(validation)
        pred[kind]=choice.astype('u1');pred[kind+'_validation']=vchoice.astype('u1')
        summary[kind]=dict(seed=seed,epochs=epochs,steps=steps,device=hw,gradient=evidence,seconds=monotonic()-start,params=sum(p.numel() for p in net.parameters()),validation=logs,best_val_ce=vce,best_val_acc=vacc,test_ce=ce,test_acc=acc)
        (out/'metrics.json').write_text(json.dumps(summary,indent=2)+'\n')
        np.savez_compressed(out/'predictions.npz',**pred)
        print('FINISHED',kind,acc,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--device',default='cuda');p.add_argument('--epochs',type=int,default=15);p.add_argument('--seed',type=int,default=6743);p.add_argument('--models',nargs='+',default=['graph','shared','rewired']);a=p.parse_args();run(a.out,a.device,a.epochs,a.models,a.seed)
